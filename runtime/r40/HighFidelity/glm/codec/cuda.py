"""NVRTC K3 encoder with the existing R39 launch convention.

Importing this module does not initialize CUDA. The CUDA path must pass
device numerical and throughput gates before relying on it for a full build.
"""

from functools import lru_cache


K3_KERNEL = "qtip_viterbi_hyb_k3_kernel"
K3_GROUPS = 1024
K3_THREADS = 256

# Unlike the R39 K1/K2 implementation, this reduction computes each
# predecessor candidate as needed. It holds only one value per state group
# across steps, avoiding the 256 live state costs per thread of a naive port.
NVRTC_K3_SOURCE = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float2 r40_hyb_pair(unsigned int state, const unsigned int* lut) {
    const unsigned int h = 34038481u * state + 76625530u;
    const unsigned int pair = lut[(h >> 17) & 511u] ^ (h & 0x80008000u);
    const __half x = __ushort_as_half(static_cast<unsigned short>(pair));
    const __half y = __ushort_as_half(static_cast<unsigned short>(pair >> 16));
    return make_float2(__half2float(x), __half2float(y));
}

extern "C" __global__ void qtip_viterbi_hyb_k3_kernel(
    const float* __restrict__ X,
    const float* __restrict__ row_w,
    const unsigned int* __restrict__ lut_g,
    unsigned char* __restrict__ bp,
    const int* __restrict__ start_state,
    const int* __restrict__ end_state,
    int* __restrict__ states_out,
    int M, int has_row_w)
{
    constexpr int groups = 1024;
    constexpr int branches = 64;
    constexpr int threads = 256;
    __shared__ float held[2][groups];
    __shared__ unsigned int lut[512];
    __shared__ unsigned char final_choice[groups];
    __shared__ float vote_cost[threads];
    __shared__ int vote_state[threads];

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const float* xr = X + static_cast<size_t>(row) * (2 * M);
    const float* wr = has_row_w ? row_w + static_cast<size_t>(row) * M : nullptr;
    unsigned char* back = bp + static_cast<size_t>(row) * M * groups;
    const float inf = __int_as_float(0x7f800000);
    const int initial = start_state[row];

    for (int i = tid; i < 512; i += threads) lut[i] = lut_g[i];
    for (int q = tid; q < groups; q += threads) {
        held[0][q] = (initial < 0 || (initial & (groups - 1)) == q) ? 0.0f : inf;
        back[q] = initial < 0 ? 0 : static_cast<unsigned char>(initial >> 10);
    }
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        const float* previous = held[m & 1];
        float* current = held[(m + 1) & 1];
        const float x0 = xr[2 * m];
        const float x1 = xr[2 * m + 1];
        const float weight = wr == nullptr ? 1.0f : wr[m];
        for (unsigned int q = tid; q < groups; q += threads) {
            float best = inf;
            unsigned int choice = 0;
            #pragma unroll 4
            for (unsigned int j = 0; j < branches; ++j) {
                const unsigned int state = (j << 10) | q;
                const float2 pair = r40_hyb_pair(state, lut);
                const float d0 = x0 - pair.x;
                const float d1 = x1 - pair.y;
                const float cost = previous[state >> 6] + weight * (d0 * d0 + d1 * d1);
                if (cost < best) {
                    best = cost;
                    choice = j;
                }
            }
            current[q] = best;
            if (m + 1 < M) back[static_cast<size_t>(m + 1) * groups + q] = choice;
            else final_choice[q] = choice;
        }
        __syncthreads();
    }

    int final_state = end_state[row];
    if (final_state < 0) {
        const float* last = held[M & 1];
        float best = inf;
        int state = 65536;
        for (int q = tid; q < groups; q += threads) {
            const int candidate_state = (static_cast<int>(final_choice[q]) << 10) | q;
            const float cost = last[q];
            if (cost < best || (cost == best && candidate_state < state)) {
                best = cost;
                state = candidate_state;
            }
        }
        vote_cost[tid] = best;
        vote_state[tid] = state;
        __syncthreads();
        for (int stride = threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float cost = vote_cost[tid + stride];
                const int candidate_state = vote_state[tid + stride];
                if (cost < vote_cost[tid] || (cost == vote_cost[tid] && candidate_state < vote_state[tid])) {
                    vote_cost[tid] = cost;
                    vote_state[tid] = candidate_state;
                }
            }
            __syncthreads();
        }
        final_state = vote_state[0];
    }

    if (tid == 0) {
        int state = final_state;
        int* result = states_out + static_cast<size_t>(row) * M;
        for (int m = M - 1; m >= 0; --m) {
            result[m] = state;
            const int q = state >> 6;
            state = (static_cast<int>(back[static_cast<size_t>(m) * groups + q]) << 10) | q;
        }
    }
}
"""


K3_NVRTC_OPTIONS = ("--fmad=false",)


@lru_cache(maxsize=2)
def _compiled_kernel(device_index):
    import torch

    with torch.cuda.device(device_index):
        return torch.cuda._compile_kernel(NVRTC_K3_SOURCE, K3_KERNEL, nvcc_options=list(K3_NVRTC_OPTIONS))


def viterbi_hyb_tailbite_cuda_k3(X, hyb_lut_fp16, row_w=None, rows_per_launch=512, collar_steps=16):
    """Encode K3 rows using R39's collar then pinned seam, with FP32 costs.

    X must be a CUDA float32 tensor containing finite, scaled pairs. The optional
    row weights must be finite and nonnegative. Callers should validate these
    when constructing the projection inputs, outside the per-tile hot path.
    """
    import torch

    if X.ndim != 2 or X.shape[1] % 2 or X.dtype != torch.float32 or not X.is_cuda:
        raise ValueError("Expected CUDA float32 X with shape [rows, 2 * steps]")
    rows, columns = X.shape
    steps = columns // 2
    if steps < 3 or collar_steps <= 0 or rows_per_launch <= 0:
        raise ValueError("Expected at least three steps and positive collar and launch sizes")
    if hyb_lut_fp16.shape != (512, 2):
        raise ValueError("HYB codebook must have shape [512, 2]")
    if row_w is not None and (row_w.shape != (rows, steps) or row_w.device != X.device):
        raise ValueError("row_w must have shape [rows, steps] on X's device")

    out = torch.empty((rows, steps), dtype=torch.int32, device=X.device)
    if not rows:
        return out
    collar = min(collar_steps, steps // 2)
    capacity = min(rows, rows_per_launch)
    lut = hyb_lut_fp16.to(device=X.device, dtype=torch.float16).contiguous().view(torch.int32)
    back = torch.empty(capacity * steps * K3_GROUPS, dtype=torch.uint8, device=X.device)
    free = torch.full((capacity,), -1, dtype=torch.int32, device=X.device)
    collar_out = torch.empty((capacity, 2 * collar), dtype=torch.int32, device=X.device)
    no_weights = X.new_empty(0)

    with torch.cuda.device(X.device):
        kernel = _compiled_kernel(X.device.index)
        for first in range(0, rows, capacity):
            last = min(first + capacity, rows)
            batch = last - first
            values = X[first:last].contiguous()
            weights = no_weights if row_w is None else row_w[first:last].float().contiguous()
            collar_values = torch.cat((values[:, -2 * collar:], values[:, :2 * collar]), dim=1)
            collar_weights = no_weights
            if row_w is not None:
                collar_weights = torch.cat((weights[:, -collar:], weights[:, :collar]), dim=1)

            launch = dict(grid=(batch, 1, 1), block=(K3_THREADS, 1, 1), shared_mem=0)
            use_weights = int(row_w is not None)
            kernel(**launch, args=[collar_values, collar_weights, lut, back, free, free, collar_out,
                                   2 * collar, use_weights])
            seam = collar_out[:batch, collar - 1].contiguous()
            kernel(**launch, args=[values, weights, lut, back, seam, seam, out[first:last],
                                   steps, use_weights])
    return out
