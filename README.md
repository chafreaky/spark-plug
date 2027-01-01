# spark-plug

Strictly lossless Rust + CUDA inference engine and OpenAI/Anthropic-compatible serving runtime for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on **NVIDIA DGX Spark (GB10, `sm_121a`)**, with integrated **Looped-DFlash2** block-diffusion speculative decoding.

## Requirements

- **Hardware**: NVIDIA DGX Spark (GB10, `sm_121a`)
- **CUDA Toolkit**: >= 12.8 (`nvcc`, `cuBLAS`, `cuBLASLt`)
- **C/C++ Toolchain**: C/C++20 compiler (`gcc` / `g++`), `pkg-config`, `python3`
- **Rust**: `cargo` (edition 2021)

## Download Weights

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
hf download cfkydev/Inkling-2-Mini-Looped-DFlash2 --local-dir ./Inkling-2-Mini-Looped-DFlash2
```

## Build

```bash
./build.sh
```

This builds:
- `./libspark_plug_kernels.so` — `sm_121a` quantized GEMM, MoE, attention, and sampling kernels
- `./libspark_plug_dflash2.so` — Native Looped-DFlash2 drafter and fast decode backend
- `./target/release/spark-plug` — Release Rust server binary

Override the CUDA architecture or parallel build jobs if needed:

```bash
CUDA_ARCH=121a JOBS=8 ./build.sh
```

## Run

Pure BF16 / Official-weights DGX Spark launch configuration (reproduces **92.4 / 100** on SparkModelBench Protocol 6 at 2,200 MHz, supporting full `1,048,576`-token context (`~1.22M` usable KV tokens at `--gpu-memory-utilization 0.75`); the earlier **95.2 / 100** v1.0.0 run enabled runtime FP8 dense projections via `SPARK_PLUG_PREFILL_FP8_DENSE=1`):

```bash
export SPARK_PLUG_DFLASH2_DIR=./Inkling-2-Mini-Looped-DFlash2
export SPARK_PLUG_DFLASH2_NVFP4=1
export SPARK_PLUG_SKIP_SOLO_BDF_COMMIT=1
export SPARK_PLUG_SECTOR_DOWN=1
export SPARK_PLUG_SECTOR_UP=1
export SPARK_PLUG_SECTOR_SKIP=1
export SPARK_PLUG_SECTOR_MIN_M=1
export SPARK_PLUG_SECTOR_MAX_T=32
export SPARK_PLUG_SECTOR_MXFP8=1
export SPARK_PLUG_SECTOR_MXFP8_MIN_M=9
export SPARK_PLUG_SECTOR_MXFP8_MAX_T=32
export SPARK_PLUG_PREFILL_MOE_LINEAR=1
export SPARK_PLUG_PF_PIECEWISE_MAX_T=8192
export SPARK_PLUG_PF_MIXED_EAGER=1
export SPARK_PLUG_SECTOR_PDL=1
export SPARK_PLUG_SECTOR_FUSE_UP_QUANT=1
export SPARK_PLUG_PREFILL_INTERLEAVE_DECODE=1
export SPARK_PLUG_PREFILL_INTERLEAVE_CHUNK=4096
export SPARK_PLUG_PREFILL_INTERLEAVE_UNBLOCK_TOKS=8
export SPARK_PLUG_PREFILL_INTERLEAVE_STEPS=1
export SPARK_PLUG_WIDE_SPEC_MAX_M=256
export SPARK_PLUG_DLOOP_PASSES=2
export SPARK_PLUG_BATCH_DLOOP_PASSES=1
export SPARK_PLUG_DLOOP_THRESH=0.62
export SPARK_PLUG_DLOOP_MAX_P=10
export SPARK_PLUG_TREE=1
export SPARK_PLUG_TREE_BRANCH_THR=0.93
export SPARK_PLUG_TREE_CONF_POW=1.3
export SPARK_PLUG_TREE_T0=11.0
export SPARK_PLUG_TREE_ALPHA=0.40
export SPARK_PLUG_LOOPFILL_WIDE=0
export SPARK_PLUG_FULL_VARLEN_GRAPH=1
export SPARK_PLUG_FULL_VARLEN_BUCKET=1
export SPARK_PLUG_FULL_VARLEN_WARM_MIN=8
export SPARK_PLUG_PRECAP_VARLEN=1
export SPARK_PLUG_PRECAP_VERIFY=1
export SPARK_PLUG_GATE_SPLIT_MAX_T=64
export SPARK_PLUG_PF_SKIP_F32_TO_BF16=1
export SPARK_PLUG_PF_FUSE_MSG2=1
export SPARK_PLUG_PF_HOIST_MSG2=1
export SPARK_PLUG_PF_GLOBAL_BF16_QKV=1
export INGINE_BATCH_DFLASH2_GRAPH=1
export INGINE_BATCH_DFLASH2_FUSED_COMMIT=1
export INGINE_BATCH_DFLASH2_NVFP4=0
export SPARK_PLUG_DFLASH2_NVFP4_FP8_COMMIT=1
export SPARK_PLUG_BATCH_NATIVE_MMA=1
export SPARK_PLUG_PREFILL_NATIVE_MMA=1
export SPARK_PLUG_BATCH_PICO12=0
export SPARK_PLUG_PICO12_MAX_M=32
export SPARK_PLUG_PREFILL_FP8_DENSE=0
export SPARK_PLUG_FP8_DENSE_MIN_M=65
export SPARK_PLUG_BATCH_FP8_DENSE_MIN_M=65
export SPARK_PLUG_BMOE_FUSED_COMBINE=1
export SPARK_PLUG_BMOE_FUSED_NVFP4_QUANT=1
export SPARK_PLUG_BMOE_COMB_MIN_T=17
export SPARK_PLUG_BMOE_COMB_MAX_T=64
export SPARK_PLUG_PREFILL_FIRST=1
export SPARK_PLUG_PREFILL_MOE_DET=1
export SPARK_PLUG_GLOBAL_KV12S=1
export SPARK_PLUG_PF_KV12S_CONTIG_CACHE=1
export SPARK_PLUG_PF_KV12S_CONTIG_MAX_L=135168
export SPARK_PLUG_PF_KV12S_CONTIG_INIT_CAP=135168
export SPARK_PLUG_EXACT_VSKIP_TAU=0
export SPARK_PLUG_INKLING_PF_GLOBAL=1
export SPARK_PLUG_INKLING_PF_SWA=1
export SPARK_PLUG_INKLING_PF_SWA_DIRECT=1
export SPARK_PLUG_INKLING_PF_BF16_DIRECT=0
export SPARK_PLUG_INKLING_PF_KV12S_DIRECT=0
export SPARK_PLUG_PF_KV12S_DIRECT_FROM_L=1048576
export SPARK_PLUG_INKLING_PF_FUSE_GATE=1
export SPARK_PLUG_INKLING_PF_W8_FUSE_GATE=0
export SPARK_PLUG_INKLING_PF_FUSE_GATE_MIN_Q=1024
export SPARK_PLUG_INKLING_PF_W8_FROM=16384
export INGINE_MOE_TN256=0
export SPARK_PLUG_SAM_BYPASS_LEN=0
export SPARK_PLUG_BATCH_SAM=1
export SPARK_PLUG_BATCH_SAM_MIN_MATCH=5
export SPARK_PLUG_BATCH_SAM_MAX_K=7
export SPARK_PLUG_BATCH_SAM_MAX_POS=24576
export INGINE_BATCH_DFLASH2_SHORTLIST=49152
export INGINE_BATCH_DFLASH2_SHORTLIST_DYN=4096
export INGINE_DFLASH2_SHORTLIST=40960
export INGINE_DFLASH2_SHORTLIST_DYN=4096
export INGINE_BATCH_DFLASH2_FP8_CONV_PROJ=1
export SPARK_PLUG_BATCH_DFLASH2_WINDOW=512
export SPARK_PLUG_VARLEN_C4_SPLITS=6
export SPARK_PLUG_VARLEN_SWA_SPLITS=3
export INGINE_BATCH_MOE_NATIVE_ROWS=64
export INGINE_BATCH_MOE_SCODES=1
export SPARK_PLUG_BMOE_MIN_M=9
export SPARK_PLUG_MOE_PADX=1
export SPARK_PLUG_BATCH_TREE=1
export SPARK_PLUG_BATCH_TREE_OPT=0
export SPARK_PLUG_BATCH_TREE_DFCOST=1
export SPARK_PLUG_BATCH_TREE_DF_SCALE_C2=0.85
export SPARK_PLUG_BATCH_TREE_DF_SCALE_C4=0.80
export SPARK_PLUG_BATCH_TREE_DF_SCALE_C4_LONG=0.60
export SPARK_PLUG_BATCH_TREE_DF_SCALE_C8=0.72
export SPARK_PLUG_BATCH_TREE_MAX_NODES_C2=8
export SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C2=16
export SPARK_PLUG_BATCH_TREE_MAX_NODES_C4=8
export SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C4=32
export SPARK_PLUG_BATCH_TREE_MAX_NODES_C8=8
export SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C8=32
export SPARK_PLUG_BATCH_TREE_FORK_SCALE=0.95
export SPARK_PLUG_BATCH_TREE_FORK_CHILD=1

./target/release/spark-plug \
  --listen 0.0.0.0:8000 \
  --model-name inkling-2-mini \
  --inkling-model ./Inkling-2-Mini \
  --inkling-dspark true \
  --num-speculative-tokens 15 \
  --max-model-len 1048576 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.75 \
  --enable-prefix-caching true
```

`libspark_plug_kernels.so` and `libspark_plug_dflash2.so` are discovered automatically in the current directory or next to the binary (override with `--inkling-kernels` / `SPARK_PLUG_DFLASH2_LIB`).

### Example Request

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
    "max_tokens": 128
  }'
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
