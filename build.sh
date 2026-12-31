#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.cargo/bin:${PATH}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT_DIR/build"
OBJ_DIR="$BUILD_DIR/obj"
NATIVE_DIR="$ROOT_DIR/third_party/native"

CUDA_ARCH="${CUDA_ARCH:-121a}"
JOBS="${JOBS:-$(nproc)}"
CXX_BIN="${CXX:-c++}"

if [[ -n "${NVCC:-}" ]]; then
  NVCC_BIN="$NVCC"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
else
  echo "error: nvcc not found (set NVCC=/path/to/nvcc)" >&2
  exit 1
fi

NVCC_BIN="$(readlink -f "$NVCC_BIN")"
CUDA_HOME="$(cd "$(dirname "$NVCC_BIN")/.." && pwd)"
CUDA_INC_FLAGS=("-I$CUDA_HOME/include")
for inc in "$CUDA_HOME/targets/sbsa-linux/include" "$CUDA_HOME/targets/$(uname -m)-linux/include"; do
  if [[ -d "$inc" ]]; then
    CUDA_INC_FLAGS+=("-I$inc")
  fi
done

CUDA_RPATH_FLAGS=("-Xlinker" "-rpath,$CUDA_HOME/lib64")
if [[ -d "$CUDA_HOME/targets/sbsa-linux/lib" ]]; then
  CUDA_RPATH_FLAGS+=("-Xlinker" "-rpath,$CUDA_HOME/targets/sbsa-linux/lib")
fi

PROBE_DIR=""
PIDS=()
cleanup() {
  local pid
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  if [[ -n "$PROBE_DIR" && -d "$PROBE_DIR" ]]; then
    rm -rf "$PROBE_DIR"
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "$OBJ_DIR"

echo "==> [1/3] Building libspark_plug_kernels.so (sm_${CUDA_ARCH})"
CUBLASLT_LINK_FLAGS=()
CUBLASLT_DEFINES=("-DSPARK_PLUG_HAS_CUBLASLT=0")
PROBE_DIR="$(mktemp -d)"
cat > "$PROBE_DIR/probe_lt.cu" <<'PROBEEOF'
#include <cublasLt.h>
extern "C" int spark_plug_cublaslt_probe(void) {
    cublasLtHandle_t h = nullptr;
    return (int)cublasLtCreate(&h);
}
PROBEEOF
if "$NVCC_BIN" -O0 -std=c++17 --shared --compiler-options -fPIC \
    "$PROBE_DIR/probe_lt.cu" -lcublasLt -o "$PROBE_DIR/libprobe_lt.so" >/dev/null 2>&1; then
  CUBLASLT_LINK_FLAGS=("-lcublasLt")
  CUBLASLT_DEFINES=("-DSPARK_PLUG_HAS_CUBLASLT=1")
fi

"$NVCC_BIN" -O3 -std=c++17 --threads 0 --shared --compiler-options -fPIC \
  "${CUBLASLT_DEFINES[@]}" \
  -gencode "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
  -I"$ROOT_DIR/kernels" \
  "$ROOT_DIR/kernels/spark_plug_inkling_kernels.cu" \
  "${CUDA_RPATH_FLAGS[@]}" \
  -lcublas "${CUBLASLT_LINK_FLAGS[@]}" -ldl \
  -o "$ROOT_DIR/libspark_plug_kernels.so"

echo "==> [2/3] Building libspark_plug_dflash2.so (sm_${CUDA_ARCH}, jobs=${JOBS})"
SHORTLIST_BIN="$NATIVE_DIR/src/kernels/draft/draft_shortlist.bin"
SHORTLIST_CPP="$BUILD_DIR/draft_shortlist_data.cpp"
python3 - "$SHORTLIST_BIN" "$SHORTLIST_CPP" <<'PYEOF'
import sys
bin_path, cpp_path = sys.argv[1], sys.argv[2]
data = open(bin_path, "rb").read()
hex_bytes = ",".join(f"0x{b:02x}" for b in data)
out = (
    "// Generated from draft_shortlist.bin\n"
    "#include \"kernels/draft/shortlist.h\"\n"
    "namespace ingine::kernels::draft {\nnamespace {\n"
    f"alignas(4) const unsigned char kBytes[] = {{{hex_bytes}}};\n"
    "}\n"
    "std::span<const std::uint32_t> draft_shortlist_ranks() {\n"
    "  return {reinterpret_cast<const std::uint32_t*>(kBytes), sizeof(kBytes) / 4};\n"
    "}\n}\n"
)
open(cpp_path, "w").write(out)
PYEOF

COMMON_INCLUDES=(
  "-I$ROOT_DIR/kernels"
  "-I$NATIVE_DIR/include"
  "-I$NATIVE_DIR/src"
  "-I$NATIVE_DIR/third_party"
)

CPP_SOURCES=(
  "$NATIVE_DIR/src/core/decode_graph.cpp"
  "$NATIVE_DIR/src/core/dtype.cpp"
  "$NATIVE_DIR/src/core/host_memory.cpp"
  "$NATIVE_DIR/src/core/safetensors.cpp"
  "$NATIVE_DIR/src/core/tensor.cpp"
  "$NATIVE_DIR/src/kernels/batch/mx_gemm.cpp"
  "$NATIVE_DIR/src/kernels/draft/gemm.cpp"
  "$SHORTLIST_CPP"
)

CU_SOURCES=(
  "$NATIVE_DIR/src/core/arena.cu"
  "$NATIVE_DIR/src/core/device.cu"
  "$NATIVE_DIR/src/kernels/batch/dense.cu"
  "$NATIVE_DIR/src/kernels/batch/draft_rows.cu"
  "$NATIVE_DIR/src/kernels/batch/moe.cu"
  "$NATIVE_DIR/src/kernels/dense/gates.cu"
  "$NATIVE_DIR/src/kernels/dense/gemv.cu"
  "$NATIVE_DIR/src/kernels/dense/mix.cu"
  "$NATIVE_DIR/src/kernels/dense/router.cu"
  "$NATIVE_DIR/src/kernels/draft/dflash2_selector.cu"
  "$NATIVE_DIR/src/kernels/draft/markov.cu"
  "$NATIVE_DIR/src/kernels/draft/shortlist.cu"
  "$NATIVE_DIR/src/kernels/head/nvfp4_head.cu"
  "$NATIVE_DIR/src/kernels/moe/moe.cu"
  "$NATIVE_DIR/src/kernels/prefill/attention.cu"
  "$NATIVE_DIR/src/kernels/prefill/fp8_gemm.cu"
  "$NATIVE_DIR/src/kernels/prefill/moe.cu"
  "$NATIVE_DIR/src/kernels/prefill/rows.cu"
  "$NATIVE_DIR/src/kernels/prefill/wgemm.cu"
  "$NATIVE_DIR/src/model/batch_dflash2.cu"
  "$NATIVE_DIR/src/model/dflash2.cu"
  "$ROOT_DIR/kernels/spark_plug_dflash2_bridge.cu"
  "$ROOT_DIR/kernels/spark_plug_attn.cu"
)

OBJECTS=()

wait_slot() {
  while (( $(jobs -rp | wc -l) >= JOBS )); do
    sleep 0.05
  done
}

for src in "${CPP_SOURCES[@]}"; do
  rel="${src#$ROOT_DIR/}"
  obj="$OBJ_DIR/${rel//\//__}.o"
  OBJECTS+=("$obj")
  wait_slot
  "$CXX_BIN" -O3 -DNDEBUG -std=gnu++20 -fPIC \
    "${COMMON_INCLUDES[@]}" "${CUDA_INC_FLAGS[@]}" \
    -c "$src" -o "$obj" &
  PIDS+=($!)
done

for src in "${CU_SOURCES[@]}"; do
  rel="${src#$ROOT_DIR/}"
  obj="$OBJ_DIR/${rel//\//__}.o"
  OBJECTS+=("$obj")
  wait_slot
  "$NVCC_BIN" -O3 -DNDEBUG -std=c++20 --expt-relaxed-constexpr \
    -Xcompiler -fPIC \
    -gencode "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
    "${COMMON_INCLUDES[@]}" \
    -x cu -c "$src" -o "$obj" &
  PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done
PIDS=()

"$NVCC_BIN" --shared -Xcompiler -fPIC \
  -gencode "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
  "${OBJECTS[@]}" \
  "${CUDA_RPATH_FLAGS[@]}" \
  -lcublasLt -lcublas -lpthread -ldl \
  -o "$ROOT_DIR/libspark_plug_dflash2.so"

echo "==> [3/3] Building Rust release binary (spark-plug)"
(cd "$ROOT_DIR" && cargo build --release)

echo "==> Build complete:"
echo "    $ROOT_DIR/libspark_plug_kernels.so"
echo "    $ROOT_DIR/libspark_plug_dflash2.so"
echo "    $ROOT_DIR/target/release/spark-plug"
