# cuDSS uniform-batch f32 bug reproducer

This project reproduces a cuDSS 0.8.0 single-precision uniform-batching bug. It
solves the same 14-by-14 symmetric quasi-definite matrix in every batch member:

```text
[ H   A^T ]
[ A   -D  ]
```

`H` and `D` are positive diagonal matrices, and `A` is sparse. Only the lower
triangle is passed to cuDSS in CSR format.

The program solves the full batch, then solves the even-numbered and final
members using `CUDSS_DATA_UBATCH_MASK`. A batch of 512 produces non-finite f32
values while f64 remains accurate; a batch of 256 works in both precisions.

## `CUDSS_DATA_UBATCH_MASK` documentation mismatch

The [online documentation](https://docs.nvidia.com/cuda/cudss/types.html#c.cudssDataParam_t.CUDSS_DATA_UBATCH_MASK)
calls the mask an `int64_t` bitmask, but the 0.8.0.10 header and runtime expect
a host `int[batch_size]` containing 0/1 values. This reproducer follows the
shipped header and runtime ABI.

## Reproduction environment

- OS: Ubuntu 24.04.4 LTS (Noble), Linux 7.0.0-28-generic, x86_64
- CPU: Intel Core Ultra 9 285K, 24 cores, 24 hardware threads
- GPU: NVIDIA GeForce RTX 5090, 32,607 MiB, compute capability 12.0
- NVIDIA driver: 595.84
- CUDA Toolkit: 13.3 (`nvcc` 13.3.33)
- cuDSS: 0.8.0.10, CUDA 13 x86_64 archive

## Build and run

Set `CMAKE_PREFIX_PATH` to the cuDSS installation and `CUDAToolkit_ROOT` to its
matching CUDA Toolkit:

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/cudss \
  -DCUDAToolkit_ROOT=/path/to/cuda
cmake --build build
./build/reproduce
```

Expected output with cuDSS 0.8.0.10:

```text
uniform batch size: 512, matrix size: 14
f64 max |x - x_expected|: 4.440892099e-16 (batch 0)
f32 max |x - x_expected|: inf (batch 340)
f64: PASS
f32: FAIL
```

The program exits successfully only when f64 passes and f32 exhibits the bug.
Pass a batch size explicitly to show the working boundary case:

```sh
./build/reproduce 256
```
