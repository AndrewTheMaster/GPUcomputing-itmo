#include "lab4/gpu.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace lab4 {
namespace {

// One thread computes one element of the N x K x P x Q output tensor.
// The input is NCHW, the filter is KCRS, and the filter is applied without
// flipping (cross-correlation), which is exactly what cuDNN does in this lab.
__global__ void direct_conv_kernel(const float* __restrict__ input,
                                   const float* __restrict__ filters,
                                   float* __restrict__ output,
                                   int n, int c, int h, int w,
                                   int k, int r, int s,
                                   int p, int q) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(n) * k * p * q;
    if (index >= total) {
        return;
    }

    // Linear index -> (batch, output channel, output row, output column).
    // The layout is contiguous, so the rightmost coordinate changes fastest.
    const int out_col = static_cast<int>(index % q);
    const std::size_t rest0 = index / q;
    const int out_row = static_cast<int>(rest0 % p);
    const std::size_t rest1 = rest0 / p;
    const int out_channel = static_cast<int>(rest1 % k);
    const int batch = static_cast<int>(rest1 / k);

    const float* input_batch =
        input + (static_cast<std::size_t>(batch) * c) * h * w;
    const float* filter_channel =
        filters + (static_cast<std::size_t>(out_channel) * c) * r * s;

    float sum = 0.0f;
    for (int channel = 0; channel < c; ++channel) {
        const float* input_plane =
            input_batch + static_cast<std::size_t>(channel) * h * w;
        const float* filter_plane =
            filter_channel + static_cast<std::size_t>(channel) * r * s;
        for (int row = 0; row < r; ++row) {
            const float* input_row =
                input_plane + static_cast<std::size_t>(out_row + row) * w + out_col;
            const float* filter_row =
                filter_plane + static_cast<std::size_t>(row) * s;
            for (int col = 0; col < s; ++col) {
                sum = fmaf(__ldg(input_row + col), __ldg(filter_row + col), sum);
            }
        }
    }
    output[index] = sum;
}

} // namespace

void launch_direct(const float* input, const float* filters, float* output,
                   const ConvShape& shape, int threads, cudaStream_t stream) {
    shape.validate();
    if (threads <= 0) {
        throw std::invalid_argument("Число потоков в блоке должно быть положительным");
    }

    const int p = shape.out_h();
    const int q = shape.out_w();
    const std::size_t total =
        static_cast<std::size_t>(shape.n) * shape.k * p * q;
    const unsigned int block = static_cast<unsigned int>(threads);
    const unsigned int grid =
        static_cast<unsigned int>((total + block - 1) / block);

    direct_conv_kernel<<<grid, block, 0, stream>>>(
        input, filters, output,
        shape.n, shape.c, shape.h, shape.w, shape.k, shape.r, shape.s, p, q);

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Запуск direct_conv_kernel: ") +
                                 cudaGetErrorString(status));
    }
}

} // namespace lab4
