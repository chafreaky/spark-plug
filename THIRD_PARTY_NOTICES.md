# Third-Party Notices (spark-plug)

`spark-plug` is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
It includes vendored and adapted components from the following third-party projects,
each retaining its original license and copyright notices:

## Frankengine / ingine / fngine (`third_party/native/`)
- **License**: Apache License, Version 2.0 (see `third_party/native/LICENSE` and `third_party/native/NOTICE`)
- **Upstream**:
  - Frankengine @ commit `21e4cc48` (Copyright 2026 Alexintosh and contributors)
  - ingine (Copyright 2026 satellitedown)
  - fngine (https://github.com/satellitedown/fngine)
  - Cinference / NInfer (https://github.com/Neroued/ninfer)
- **Modifications** (Apache-2.0 §4(b) notice): Only the minimal CUDA/C++ core,
  kernel, and DFlash2 drafter subset required by `libspark_plug_dflash2.so` is
  vendored, with `sm_121a` kernel optimizations, Looped-DFlash2 / batched
  verification integrations, and `spdlog` removal (`std::fprintf(stderr, ...)`)
  applied to the following 22 modified files (each carrying an inline §4(b) header notice):
  - `third_party/native/src/core/host_memory.cpp`
  - `third_party/native/src/kernels/batch/dense.cu`
  - `third_party/native/src/kernels/batch/dense.h`
  - `third_party/native/src/kernels/batch/moe.cu`
  - `third_party/native/src/kernels/batch/moe.h`
  - `third_party/native/src/kernels/dense/dense.h`
  - `third_party/native/src/kernels/dense/gemv.cu`
  - `third_party/native/src/kernels/dense/mix.cu`
  - `third_party/native/src/kernels/draft/shortlist.cu`
  - `third_party/native/src/kernels/draft/shortlist.h`
  - `third_party/native/src/kernels/head/nvfp4_head.cu`
  - `third_party/native/src/kernels/head/nvfp4_head.h`
  - `third_party/native/src/kernels/moe/moe.cu`
  - `third_party/native/src/kernels/prefill/attention.cu`
  - `third_party/native/src/kernels/prefill/fp8_gemm.cu`
  - `third_party/native/src/kernels/prefill/prefill.h`
  - `third_party/native/src/kernels/prefill/rows.cu`
  - `third_party/native/src/kernels/prefill/wgemm.cu`
  - `third_party/native/src/model/batch_dflash2.cu`
  - `third_party/native/src/model/batch_dflash2.h`
  - `third_party/native/src/model/dflash2.cu`
  - `third_party/native/src/model/dflash2.h`

## knapcio/Inkling-2-Mini-1x-DGX-Spark (`kernels/inkling_prefill_attn.cuh`)
- **License**: MIT License
- **Upstream**: https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark
- **Copyright**: Copyright (c) 2026 Zbigniew Majewski

```text
MIT License

Copyright (c) 2026 Zbigniew Majewski

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## devteapot/Sparkles (`kernels/affq4_sm121.cuh`)
- **License**: MIT License
- **Upstream**: https://github.com/devteapot/Sparkles
- **Copyright**: Copyright (c) 2026 Sparkles Contributors

```text
MIT License

Copyright (c) 2026 Sparkles Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## nlohmann/json (`third_party/native/third_party/nlohmann/`)
- **License**: MIT License (see `third_party/native/third_party/nlohmann/LICENSE.MIT`)
- **Copyright**: Copyright (c) 2013-2025 Niels Lohmann

## NVIDIA CUDA Toolkit & cuBLAS
- Building and running `spark-plug` links against the NVIDIA CUDA runtime, cuBLAS, and
  cuBLASLt libraries provided by the host NVIDIA CUDA Toolkit, subject to
  NVIDIA's license terms.

## Rust Crates (`Cargo.toml` / `Cargo.lock`)
- Rust dependencies are resolved by Cargo at build time under their respective
  open-source licenses (predominantly MIT / Apache-2.0).
