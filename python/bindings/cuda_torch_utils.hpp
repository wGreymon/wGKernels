#pragma once

#include "torch_utils.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace wgkernel::py_utils {

inline cudaStream_t current_cuda_stream(const py::handle& tensor) {
    const py::module_ torch = py::module_::import("torch");
    const py::object stream = torch.attr("cuda").attr("current_stream")(tensor.attr("device"));
    const auto stream_ptr = stream.attr("cuda_stream").cast<std::uintptr_t>();
    return reinterpret_cast<cudaStream_t>(stream_ptr);
}

inline void check_cuda_status(const cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

inline py::object make_cuda_workspace(const std::size_t bytes, const py::handle& like_tensor) {
    if (bytes == 0) {
        return py::none();
    }
    return make_empty_tensor(
        {static_cast<std::int64_t>(bytes)},
        like_tensor.attr("device"),
        "uint8");
}

}  // namespace wgkernel::py_utils
