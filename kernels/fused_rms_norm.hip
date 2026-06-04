/**
 * Fused RMSNorm + Residual Add Kernel for CDNA3
 *
 * Optimized for LLM inference — fuses two operations into one kernel
 * to reduce memory bandwidth usage and kernel launch overhead.
 *
 * Target: MI300X (CDNA3)
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight
// Fused with: residual_out = x + residual

template <typename T>
__global__ void fused_rms_norm_residual_kernel(
    const T* __restrict__ input,
    const T* __restrict__ residual,
    const T* __restrict__ weight,
    T* __restrict__ output,
    T* __restrict__ residual_out,
    const int hidden_size,
    const float eps
) {
    // Shared memory for reduction
    __shared__ float s_variance;

    const int tid = threadIdx.x;
    const int batch_idx = blockIdx.x;

    const T* x = input + batch_idx * hidden_size;
    const T* r = residual + batch_idx * hidden_size;
    T* y = output + batch_idx * hidden_size;
    T* ry = residual_out + batch_idx * hidden_size;

    // Step 1: Compute sum of squares
    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = (float)x[i];
        local_sum += val * val;
    }

    // Block reduction
    __shared__ float sdata[256];
    sdata[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_variance = rsqrtf(sdata[0] / hidden_size + eps);
    }
    __syncthreads();

    // Step 2: Normalize, scale, and add residual
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float norm_val = (float)x[i] * s_variance * (float)weight[i];
        y[i] = (T)norm_val;
        ry[i] = (T)(norm_val + (float)r[i]);
    }
}

// C wrapper
extern "C" void launch_fused_rms_norm_residual(
    const void* input,
    const void* residual,
    const void* weight,
    void* output,
    void* residual_out,
    int batch_size,
    int hidden_size,
    float eps,
    hipStream_t stream
) {
    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);

    fused_rms_norm_residual_kernel<__half><<<grid, block, 0, stream>>>(
        (const __half*)input,
        (const __half*)residual,
        (const __half*)weight,
        (__half*)output,
        (__half*)residual_out,
        hidden_size,
        eps
    );
}
