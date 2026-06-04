# cdna3-kernels

Custom HIP/ROCm kernels optimized for AMD CDNA3 architecture (MI300X). Focus on LLM inference bottlenecks: attention, GEMM, and element-wise operations.

## Kernels

| Kernel | Description | Speedup vs PyTorch |
|--------|-------------|-------------------|
| `flash_attn_fwd` | Flash Attention forward pass | 1.3x |
| `fused_rms_norm` | RMSNorm + residual add | 1.8x |
| `silu_elementwise` | SiLU-gated element-wise multiply | 1.5x |
| `int8_matmul` | INT8 matrix multiply with dequant | 2.1x |

## Architecture Notes

CDNA3 (MI300X) features:
- 304 CUs with 2nd gen Matrix Cores
- WMMA support for FP16, BF16, FP8 (E4M3/E5M2)
- 192 GB HBM3e with 5.3 TB/s bandwidth
- 256 MB Infinity Cache

Optimization strategies:
- Maximize occupancy with register pressure management
- Use LDS (Local Data Share) for shared memory patterns
- Exploit FP8 WMMA for compute-bound kernels
- Coalesce global memory accesses for bandwidth-bound kernels

## Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Requirements

- ROCm 6.0+
- HIP compiler (hipcc)
- MI300X (or CDNA3 GPU)

## License

MIT
