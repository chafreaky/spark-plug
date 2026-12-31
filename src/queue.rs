use std::collections::HashMap;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SchedulerPolicy {
    Fcfs = 0,
    Priority = 1,
    Sjf = 2,
    FairShare = 3,
}

impl SchedulerPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fcfs => "fcfs",
            Self::Priority => "priority",
            Self::Sjf => "sjf",
            Self::FairShare => "fair_share",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Fcfs,
            1 => Self::Priority,
            2 => Self::Sjf,
            3 => Self::FairShare,
            _ => Self::Priority,
        }
    }
}

impl FromStr for SchedulerPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fcfs" => Ok(Self::Fcfs),
            "priority" => Ok(Self::Priority),
            "sjf" => Ok(Self::Sjf),
            "fair_share" | "fair-share" => Ok(Self::FairShare),
            other => Err(format!(
                "unsupported scheduling_policy '{}': expected fcfs, priority, sjf, or fair_share",
                other
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    High = 2,
    Normal = 1,
    Low = 0,
}

impl Priority {
    pub fn from_header(val: Option<&str>) -> Self {
        match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("high") | Some("urgent") | Some("2") => Priority::High,
            Some("low") | Some("background") | Some("0") => Priority::Low,
            _ => Priority::Normal,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Priority::High => "high",
            Priority::Normal => "normal",
            Priority::Low => "low",
        }
    }
}

struct Waiter {
    priority: u8,
    seq: u64,
    enqueued_at: Instant,
    est_tokens: usize,
    tenant: String,
    notify: Arc<Notify>,
    cancelled: Arc<AtomicBool>,
    in_queue: Arc<AtomicBool>,
    fair_share_charged: Arc<AtomicBool>,
}

struct WaiterState {
    waiters: Vec<Waiter>,
    tenant_dispatches: HashMap<String, u64>,
}

impl WaiterState {
    fn record_tenant_dispatch(&mut self, tenant: &str) {
        let entry = self
            .tenant_dispatches
            .entry(tenant.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(1);
        if self.tenant_dispatches.len() > 1024 {
            if let Some(&min_val) = self.tenant_dispatches.values().min() {
                if min_val > 0 {
                    for v in self.tenant_dispatches.values_mut() {
                        *v = v.saturating_sub(min_val);
                    }
                }
                self.tenant_dispatches.retain(|_, v| *v > 0);
            }
        }
    }
}

#[derive(Debug)]
pub enum QueueError {
    Full,
    Timeout,
}

pub struct SlotGuard {
    permit: Option<OwnedSemaphorePermit>,
    queue: Arc<PriorityQueue>,
}

impl SlotGuard {
    fn new(permit: OwnedSemaphorePermit, queue: Arc<PriorityQueue>) -> Self {
        queue.running.fetch_add(1, Ordering::Relaxed);
        Self {
            permit: Some(permit),
            queue,
        }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        // Release permit before decrementing running and waking next waiter.
        let _ = self.permit.take();
        self.queue.running.fetch_sub(1, Ordering::Relaxed);
        self.queue.wake_next();
    }
}

struct WaitingGuard {
    queue: Arc<PriorityQueue>,
    cancelled: Arc<AtomicBool>,
    active: bool,
}

impl WaitingGuard {
    fn new(queue: Arc<PriorityQueue>, cancelled: Arc<AtomicBool>) -> Self {
        queue.waiting.fetch_add(1, Ordering::Relaxed);
        Self {
            queue,
            cancelled,
            active: true,
        }
    }

    fn disarm(&mut self) {
        if self.active {
            self.active = false;
            self.cancelled.store(true, Ordering::Release);
            self.queue.waiting.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        let was_active = self.active;
        self.disarm();
        if was_active && self.queue.semaphore.available_permits() > 0 {
            self.queue.wake_next();
        }
    }
}

pub struct PriorityQueue {
    semaphore: Arc<Semaphore>,
    max_concurrency: usize,
    max_depth: usize,
    timeout: Duration,
    policy: AtomicU8,
    policy_explicit: AtomicBool,
    age_quantum_ms: u64,
    seq: AtomicU64,
    running: AtomicUsize,
    waiting: AtomicUsize,
    state: Mutex<WaiterState>,
    kv_pressure: AtomicBool,
    kv_pressure_ratio_bps: AtomicU64,
}

impl PriorityQueue {
    pub fn new(max_concurrency: usize, max_depth: usize, timeout_ms: u64) -> Arc<Self> {
        let q = Self::new_with_policy(
            max_concurrency,
            max_depth,
            timeout_ms,
            SchedulerPolicy::Priority,
            150,
        );
        q.policy_explicit.store(false, Ordering::Release);
        q
    }

    pub fn new_with_policy(
        max_concurrency: usize,
        max_depth: usize,
        timeout_ms: u64,
        policy: SchedulerPolicy,
        age_quantum_ms: u64,
    ) -> Arc<Self> {
        let max_conc = max_concurrency.max(1);
        Arc::new(Self {
            semaphore: Arc::new(Semaphore::new(max_conc)),
            max_concurrency: max_conc,
            max_depth,
            timeout: Duration::from_millis(timeout_ms.max(100)),
            policy: AtomicU8::new(policy as u8),
            policy_explicit: AtomicBool::new(true),
            age_quantum_ms,
            seq: AtomicU64::new(0),
            running: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            state: Mutex::new(WaiterState {
                waiters: Vec::new(),
                tenant_dispatches: HashMap::new(),
            }),
            kv_pressure: AtomicBool::new(false),
            kv_pressure_ratio_bps: AtomicU64::new(0),
        })
    }

    pub fn policy(&self) -> SchedulerPolicy {
        SchedulerPolicy::from_u8(self.policy.load(Ordering::Acquire))
    }

    pub fn set_policy(&self, policy: SchedulerPolicy) {
        self.policy.store(policy as u8, Ordering::Release);
        self.policy_explicit.store(true, Ordering::Release);
    }

    pub fn is_policy_explicit(&self) -> bool {
        self.policy_explicit.load(Ordering::Acquire)
    }

    pub fn set_kv_pressure(&self, high_pressure: bool) {
        self.kv_pressure.store(high_pressure, Ordering::Release);
        let target_bps = if high_pressure { 9500 } else { 0 };
        self.kv_pressure_ratio_bps
            .store(target_bps, Ordering::Release);
    }

    pub fn set_kv_pressure_ratio(&self, ratio: f64) {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let bps = (clamped * 10_000.0).round() as u64;
        self.kv_pressure_ratio_bps.store(bps, Ordering::Release);
        self.kv_pressure.store(clamped >= 0.90, Ordering::Release);
    }

    pub fn kv_pressure(&self) -> bool {
        self.kv_pressure.load(Ordering::Acquire)
    }

    pub fn kv_pressure_ratio(&self) -> f64 {
        (self.kv_pressure_ratio_bps.load(Ordering::Acquire) as f64) / 10_000.0
    }

    pub fn can_admit(&self, est_tokens: usize, is_decode_continuation: bool) -> bool {
        if !self.kv_pressure.load(Ordering::Acquire) {
            return true;
        }
        if is_decode_continuation {
            return true;
        }
        est_tokens <= 64
    }

    pub fn running_count(&self) -> usize {
        self.running.load(Ordering::Relaxed)
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    pub async fn depth(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    fn age_steps(&self, now: Instant, enqueued_at: Instant) -> u64 {
        if self.age_quantum_ms == 0 {
            return 0;
        }
        now.saturating_duration_since(enqueued_at).as_millis() as u64 / self.age_quantum_ms
    }

    fn is_better_candidate(
        &self,
        cand: &Waiter,
        best: &Waiter,
        policy: SchedulerPolicy,
        now: Instant,
        tenant_dispatches: &HashMap<String, u64>,
    ) -> bool {
        let cand_age = self.age_steps(now, cand.enqueued_at);
        let best_age = self.age_steps(now, best.enqueued_at);
        let cand_eff_prio = (cand.priority as u64).saturating_add(cand_age);
        let best_eff_prio = (best.priority as u64).saturating_add(best_age);

        match policy {
            SchedulerPolicy::Fcfs => cand.seq < best.seq,
            SchedulerPolicy::Priority => {
                (cand_eff_prio, std::cmp::Reverse(cand.seq))
                    > (best_eff_prio, std::cmp::Reverse(best.seq))
            }
            SchedulerPolicy::Sjf => {
                let cand_size = cand
                    .est_tokens
                    .saturating_sub((cand_age as usize).saturating_mul(512));
                let best_size = best
                    .est_tokens
                    .saturating_sub((best_age as usize).saturating_mul(512));
                (
                    std::cmp::Reverse(cand_size),
                    cand_eff_prio,
                    std::cmp::Reverse(cand.seq),
                ) > (
                    std::cmp::Reverse(best_size),
                    best_eff_prio,
                    std::cmp::Reverse(best.seq),
                )
            }
            SchedulerPolicy::FairShare => {
                let cand_disp = tenant_dispatches.get(&cand.tenant).copied().unwrap_or(0);
                let best_disp = tenant_dispatches.get(&best.tenant).copied().unwrap_or(0);
                (
                    std::cmp::Reverse(cand_disp),
                    cand_eff_prio,
                    std::cmp::Reverse(cand.seq),
                ) > (
                    std::cmp::Reverse(best_disp),
                    best_eff_prio,
                    std::cmp::Reverse(best.seq),
                )
            }
        }
    }

    fn wake_next(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waiters.retain(|w| !w.cancelled.load(Ordering::Acquire));
        if st.waiters.is_empty() {
            return;
        }
        let now = Instant::now();
        let policy = self.policy();
        let mut best_idx = 0usize;
        for idx in 1..st.waiters.len() {
            if self.is_better_candidate(
                &st.waiters[idx],
                &st.waiters[best_idx],
                policy,
                now,
                &st.tenant_dispatches,
            ) {
                best_idx = idx;
            }
        }
        let w = st.waiters.swap_remove(best_idx);
        if policy == SchedulerPolicy::FairShare
            && !w.fair_share_charged.swap(true, Ordering::AcqRel)
        {
            st.record_tenant_dispatch(&w.tenant);
        }
        w.in_queue.store(false, Ordering::Release);
        w.notify.notify_one();
    }

    pub async fn acquire(
        self: &Arc<Self>,
        priority: Priority,
    ) -> Result<(SlotGuard, u64), QueueError> {
        self.acquire_with_meta(priority, 0, None).await
    }

    pub async fn acquire_with_meta(
        self: &Arc<Self>,
        priority: Priority,
        est_tokens: usize,
        tenant: Option<String>,
    ) -> Result<(SlotGuard, u64), QueueError> {
        let start = Instant::now();
        let tenant_key = tenant
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "_anon".to_string());

        // Fast path: slot immediately available
        if let Ok(permit) = self.semaphore.clone().try_acquire_owned() {
            if self.policy() == SchedulerPolicy::FairShare {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.record_tenant_dispatch(&tenant_key);
            }
            return Ok((SlotGuard::new(permit, self.clone()), 0));
        }

        let deadline = start + self.timeout;
        let my_notify = Arc::new(Notify::new());
        let my_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        let in_queue = Arc::new(AtomicBool::new(true));
        let fair_share_charged = Arc::new(AtomicBool::new(false));

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.waiters.retain(|w| !w.cancelled.load(Ordering::Acquire));
            if self.waiting.load(Ordering::Relaxed) >= self.max_depth
                || st.waiters.len() >= self.max_depth
            {
                return Err(QueueError::Full);
            }
            st.waiters.push(Waiter {
                priority: priority as u8,
                seq: my_seq,
                enqueued_at: start,
                est_tokens,
                tenant: tenant_key.clone(),
                notify: my_notify.clone(),
                cancelled: cancelled.clone(),
                in_queue: in_queue.clone(),
                fair_share_charged: fair_share_charged.clone(),
            });
        }

        let mut waiting_guard = WaitingGuard::new(self.clone(), cancelled.clone());

        loop {
            if let Ok(permit) = self.semaphore.clone().try_acquire_owned() {
                waiting_guard.disarm();
                if self.policy() == SchedulerPolicy::FairShare
                    && !fair_share_charged.swap(true, Ordering::AcqRel)
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.record_tenant_dispatch(&tenant_key);
                }
                let wait_ms = start.elapsed().as_millis() as u64;
                return Ok((SlotGuard::new(permit, self.clone()), wait_ms));
            }

            let now = Instant::now();
            if now >= deadline {
                return Err(QueueError::Timeout);
            }

            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !in_queue.load(Ordering::Acquire) {
                    in_queue.store(true, Ordering::Release);
                    st.waiters.push(Waiter {
                        priority: priority as u8,
                        seq: my_seq,
                        enqueued_at: start,
                        est_tokens,
                        tenant: tenant_key.clone(),
                        notify: my_notify.clone(),
                        cancelled: cancelled.clone(),
                        in_queue: in_queue.clone(),
                        fair_share_charged: fair_share_charged.clone(),
                    });
                }
            }

            // Re-check semaphore after ensuring we are registered in queue to prevent lost wakeups.
            if let Ok(permit) = self.semaphore.clone().try_acquire_owned() {
                waiting_guard.disarm();
                if self.policy() == SchedulerPolicy::FairShare
                    && !fair_share_charged.swap(true, Ordering::AcqRel)
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.record_tenant_dispatch(&tenant_key);
                }
                let wait_ms = start.elapsed().as_millis() as u64;
                return Ok((SlotGuard::new(permit, self.clone()), wait_ms));
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(QueueError::Timeout);
            }
            let _ = tokio::time::timeout(remaining, my_notify.notified()).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn running_and_waiting_counts_track_lifecycle() {
        let q = PriorityQueue::new(1, 4, 2000);
        assert_eq!(q.max_concurrency(), 1);
        assert_eq!(q.running_count(), 0);
        assert_eq!(q.waiting_count(), 0);

        let (g1, w1) = q.acquire(Priority::Normal).await.unwrap();
        assert_eq!(w1, 0);
        assert_eq!(q.running_count(), 1);
        assert_eq!(q.waiting_count(), 0);

        let q2 = q.clone();
        let waiter_task = tokio::spawn(async move { q2.acquire(Priority::High).await });
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(q.running_count(), 1);
        assert_eq!(q.waiting_count(), 1);
        assert_eq!(q.depth().await, 1);

        drop(g1);
        let (g2, _) = waiter_task.await.unwrap().unwrap();
        assert_eq!(q.running_count(), 1);
        assert_eq!(q.waiting_count(), 0);
        drop(g2);
        assert_eq!(q.running_count(), 0);
        assert_eq!(q.waiting_count(), 0);
    }

    #[tokio::test]
    async fn timeout_and_cancelled_future_clean_up_waiters() {
        let q = PriorityQueue::new(1, 1, 100);
        let (g1, _) = q.acquire(Priority::Normal).await.unwrap();

        // 1. Timeout clears waiting count & heap capacity
        let err = q.acquire(Priority::Normal).await;
        assert!(matches!(err, Err(QueueError::Timeout)));
        assert_eq!(q.waiting_count(), 0);
        assert_eq!(q.depth().await, 0);

        // 2. Aborted/dropped acquire future cleans up waiting count & heap capacity
        let q_abort = q.clone();
        let handle = tokio::spawn(async move { q_abort.acquire(Priority::Low).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(q.waiting_count(), 1);
        handle.abort();
        let _ = handle.await;
        assert_eq!(q.waiting_count(), 0);

        // 3. After both cleanups, max_depth=1 can still accept a new waiter (no leaked stale Waiter)
        let q_next = q.clone();
        let next_task = tokio::spawn(async move { q_next.acquire(Priority::High).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(q.waiting_count(), 1);
        drop(g1);
        let (g2, _) = next_task.await.unwrap().unwrap();
        assert_eq!(q.waiting_count(), 0);
        assert_eq!(q.running_count(), 1);
        drop(g2);
        assert_eq!(q.running_count(), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn notified_waiter_cancellation_propagates_wakeup_without_stalls() {
        for _ in 0..10 {
            let q = PriorityQueue::new(1, 10, 400);
            let (g1, _) = q.acquire(Priority::Normal).await.unwrap();

            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let q_high = q.clone();
            let high_task = tokio::spawn(async move {
                tokio::select! {
                    biased;
                    _ = rx => Err(QueueError::Timeout),
                    res = q_high.acquire(Priority::High) => res.map(|_| ()),
                }
            });

            let q_norm = q.clone();
            let norm_task = tokio::spawn(async move {
                let t0 = Instant::now();
                let (guard, _) = q_norm.acquire(Priority::Normal).await.unwrap();
                let elapsed = t0.elapsed();
                drop(guard);
                elapsed
            });

            // Yield so both waiters register in heap before g1 drops.
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            assert_eq!(q.waiting_count(), 2);

            // Drop g1 and cancel the High waiter in the same tick.
            drop(g1);
            let _ = tx.send(());
            let _ = high_task.await;

            let elapsed = tokio::time::timeout(Duration::from_millis(100), norm_task)
                .await
                .expect("normal waiter stalled after high waiter cancellation")
                .unwrap();
            assert!(
                elapsed < Duration::from_millis(50),
                "normal waiter took {:?} (expected < 50ms)",
                elapsed
            );
            assert_eq!(q.running_count(), 0);
            assert_eq!(q.waiting_count(), 0);
        }
    }

    #[tokio::test]
    async fn slot_guard_drop_outside_tokio_wakes_waiter_promptly() {
        let q = PriorityQueue::new(1, 4, 2000);
        let (g1, _) = q.acquire(Priority::Normal).await.unwrap();

        let q_wait = q.clone();
        let waiter = tokio::spawn(async move {
            let t0 = Instant::now();
            let (g2, _) = q_wait.acquire(Priority::Normal).await.unwrap();
            let elapsed = t0.elapsed();
            drop(g2);
            elapsed
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(q.waiting_count(), 1);

        let t_drop = Instant::now();
        let handle = std::thread::spawn(move || {
            drop(g1);
        });
        handle.join().unwrap();

        let elapsed = tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("waiter stalled after off-runtime SlotGuard drop")
            .unwrap();
        let since_drop = t_drop.elapsed();
        assert!(
            since_drop < Duration::from_millis(50),
            "waiter took {:?} after off-runtime drop (expected < 50ms, elapsed={:?})",
            since_drop,
            elapsed
        );
        assert_eq!(q.running_count(), 0);
        assert_eq!(q.waiting_count(), 0);
    }

    #[tokio::test]
    async fn priority_aging_prevents_low_waiter_starvation() {
        let q = PriorityQueue::new_with_policy(1, 16, 2000, SchedulerPolicy::Priority, 40);
        let (blocker, _) = q.acquire(Priority::Normal).await.unwrap();

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let q_low = q.clone();
        let o_low = order.clone();
        let low_task = tokio::spawn(async move {
            let (g, _) = q_low.acquire(Priority::Low).await.unwrap();
            o_low.lock().unwrap().push("low");
            drop(g);
        });

        // Wait long enough (>120ms = 3+ quanta) so Low ages past High (0 + 3 > 2).
        tokio::time::sleep(Duration::from_millis(140)).await;

        let q_high = q.clone();
        let o_high = order.clone();
        let high_task = tokio::spawn(async move {
            let (g, _) = q_high.acquire(Priority::High).await.unwrap();
            o_high.lock().unwrap().push("high");
            drop(g);
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(blocker);

        low_task.await.unwrap();
        high_task.await.unwrap();

        let recorded = order.lock().unwrap().clone();
        assert_eq!(recorded, vec!["low", "high"]);
        assert_eq!(q.waiting_count(), 0);
    }

    #[tokio::test]
    async fn fcfs_sjf_and_fair_share_policies_order_waiters() {
        // 1. FCFS ignores Priority
        {
            let q = PriorityQueue::new_with_policy(1, 16, 2000, SchedulerPolicy::Fcfs, 150);
            let (blocker, _) = q.acquire(Priority::Normal).await.unwrap();
            let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

            let q1 = q.clone();
            let o1 = order.clone();
            let t1 = tokio::spawn(async move {
                let (g, _) = q1.acquire(Priority::Low).await.unwrap();
                o1.lock().unwrap().push("first_low");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;

            let q2 = q.clone();
            let o2 = order.clone();
            let t2 = tokio::spawn(async move {
                let (g, _) = q2.acquire(Priority::High).await.unwrap();
                o2.lock().unwrap().push("second_high");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;
            drop(blocker);

            t1.await.unwrap();
            t2.await.unwrap();
            assert_eq!(
                *order.lock().unwrap(),
                vec!["first_low", "second_high"]
            );
        }

        // 2. SJF picks shorter est_tokens first
        {
            let q = PriorityQueue::new_with_policy(1, 16, 2000, SchedulerPolicy::Sjf, 1000);
            let (blocker, _) = q.acquire(Priority::Normal).await.unwrap();
            let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

            let q1 = q.clone();
            let o1 = order.clone();
            let t1 = tokio::spawn(async move {
                let (g, _) = q1.acquire_with_meta(Priority::Normal, 4096, None).await.unwrap();
                o1.lock().unwrap().push("long");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;

            let q2 = q.clone();
            let o2 = order.clone();
            let t2 = tokio::spawn(async move {
                let (g, _) = q2.acquire_with_meta(Priority::Normal, 32, None).await.unwrap();
                o2.lock().unwrap().push("short");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;
            drop(blocker);

            t1.await.unwrap();
            t2.await.unwrap();
            assert_eq!(*order.lock().unwrap(), vec!["short", "long"]);
        }

        // 3. FairShare balances tenants when one tenant already dispatched more requests
        {
            let q = PriorityQueue::new_with_policy(1, 16, 2000, SchedulerPolicy::FairShare, 1000);
            // Tenant A runs 2 fast-path requests first
            let (ga1, _) = q
                .acquire_with_meta(Priority::Normal, 10, Some("tenant-a".into()))
                .await
                .unwrap();
            drop(ga1);
            let (ga2, _) = q
                .acquire_with_meta(Priority::Normal, 10, Some("tenant-a".into()))
                .await
                .unwrap();
            drop(ga2);

            let (blocker, _) = q
                .acquire_with_meta(Priority::Normal, 10, Some("tenant-a".into()))
                .await
                .unwrap();
            let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

            let qa = q.clone();
            let oa = order.clone();
            let ta = tokio::spawn(async move {
                let (g, _) = qa
                    .acquire_with_meta(Priority::High, 10, Some("tenant-a".into()))
                    .await
                    .unwrap();
                oa.lock().unwrap().push("tenant-a");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;

            let qb = q.clone();
            let ob = order.clone();
            let tb = tokio::spawn(async move {
                let (g, _) = qb
                    .acquire_with_meta(Priority::Low, 10, Some("tenant-b".into()))
                    .await
                    .unwrap();
                ob.lock().unwrap().push("tenant-b");
                drop(g);
            });
            tokio::time::sleep(Duration::from_millis(15)).await;
            drop(blocker);

            ta.await.unwrap();
            tb.await.unwrap();
            assert_eq!(*order.lock().unwrap(), vec!["tenant-b", "tenant-a"]);
        }
    }

    #[test]
    fn kv_pressure_headroom_and_policy_parsing() {
        assert_eq!(SchedulerPolicy::from_str("fcfs").unwrap(), SchedulerPolicy::Fcfs);
        assert_eq!(SchedulerPolicy::from_str("priority").unwrap(), SchedulerPolicy::Priority);
        assert_eq!(SchedulerPolicy::from_str("sjf").unwrap(), SchedulerPolicy::Sjf);
        assert_eq!(
            SchedulerPolicy::from_str("fair-share").unwrap(),
            SchedulerPolicy::FairShare
        );
        assert_eq!(
            SchedulerPolicy::from_str("fair_share").unwrap(),
            SchedulerPolicy::FairShare
        );
        assert!(SchedulerPolicy::from_str("unknown").is_err());

        let q = PriorityQueue::new(4, 16, 1000);
        assert_eq!(q.policy(), SchedulerPolicy::Priority);
        assert!(!q.kv_pressure());
        assert!(q.can_admit(4096, false));

        q.set_kv_pressure_ratio(0.92);
        assert!(q.kv_pressure());
        assert!((q.kv_pressure_ratio() - 0.92).abs() < 1e-3);
        assert!(q.can_admit(4096, true)); // decode continuations always admitted
        assert!(q.can_admit(64, false)); // tiny prefills admitted
        assert!(!q.can_admit(512, false)); // large new prefills deferred under pressure

        q.set_kv_pressure(false);
        assert!(!q.kv_pressure());
        assert!(q.can_admit(4096, false));
    }

    #[tokio::test]
    async fn fair_share_fast_path_prunes_tenant_dispatches_over_1024() {
        let q = PriorityQueue::new_with_policy(2, 16, 1000, SchedulerPolicy::FairShare, 1000);
        // Run 2 fast-path requests for heavy tenant first
        for _ in 0..2 {
            let (g, _) = q
                .acquire_with_meta(Priority::Normal, 10, Some("heavy".into()))
                .await
                .unwrap();
            drop(g);
        }
        // Run 1100 distinct single-request tenants on the fast path; pruning must bound map <= 1024
        for i in 0..1100 {
            let (g, _) = q
                .acquire_with_meta(Priority::Normal, 10, Some(format!("t-{}", i)))
                .await
                .unwrap();
            drop(g);
        }
        let st = q.state.lock().unwrap();
        assert!(
            st.tenant_dispatches.len() <= 1024,
            "expected tenant_dispatches pruned <= 1024, got {}",
            st.tenant_dispatches.len()
        );
        assert_eq!(st.tenant_dispatches.get("heavy").copied(), Some(1));
    }

    #[tokio::test]
    async fn fair_share_permit_steal_does_not_double_charge_waiter() {
        let q = PriorityQueue::new_with_policy(1, 16, 2000, SchedulerPolicy::FairShare, 1000);
        let (blocker, _) = q
            .acquire_with_meta(Priority::Normal, 10, Some("tenant-a".into()))
            .await
            .unwrap();

        let qb = q.clone();
        let tb = tokio::spawn(async move {
            let (g, _) = qb
                .acquire_with_meta(Priority::Normal, 10, Some("tenant-b".into()))
                .await
                .unwrap();
            drop(g);
        });
        tokio::time::sleep(Duration::from_millis(15)).await;

        // Release blocker so wake_next() pops tenant-b and sets fair_share_charged = true,
        // then immediately steal the permit on fast path with tenant-a before tb runs.
        drop(blocker);
        let (steal, _) = q
            .acquire_with_meta(Priority::Normal, 10, Some("tenant-a".into()))
            .await
            .unwrap();
        // Yield so tb wakes up, fails try_acquire_owned(), and re-queues without double-charging.
        tokio::time::sleep(Duration::from_millis(15)).await;
        drop(steal);
        tb.await.unwrap();

        let st = q.state.lock().unwrap();
        assert_eq!(st.tenant_dispatches.get("tenant-a").copied(), Some(2));
        assert_eq!(st.tenant_dispatches.get("tenant-b").copied(), Some(1));
    }
}
