#pragma once

#include "wgkernel/cuda/error_check.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace wgkernel::cuda {

class CudaEventTimer {
public:
    CudaEventTimer() {
        if (cudaEventCreate(&start_) != cudaSuccess) {
            throw std::runtime_error("Failed to create CUDA start event");
        }
        if (cudaEventCreate(&stop_) != cudaSuccess) {
            cudaEventDestroy(start_);
            throw std::runtime_error("Failed to create CUDA stop event");
        }
    }

    ~CudaEventTimer() {
        cudaEventDestroy(stop_);
        cudaEventDestroy(start_);
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        WGKERNEL_CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    float stop(cudaStream_t stream = nullptr) {
        WGKERNEL_CUDA_CHECK(cudaEventRecord(stop_, stream));
        WGKERNEL_CUDA_CHECK(cudaEventSynchronize(stop_));

        float elapsed_ms = 0.0f;
        WGKERNEL_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
        return elapsed_ms;
    }

private:
    cudaEvent_t start_ {};
    cudaEvent_t stop_ {};
};

}  // namespace wgkernel::cuda
