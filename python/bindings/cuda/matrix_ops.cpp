#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/gemm.hpp"
#include "cuda/gemv.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_sgemm(
    const py::object& lhs_obj,
    const py::object& rhs_obj,
    const std::string& algo) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", true, "float32", 2);
    const py::object rhs = require_tensor(rhs_obj, "rhs", true, "float32", 2);
    require_same_device(lhs, rhs, "sgemm");

    const std::int64_t m = lhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k = lhs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t rhs_k = rhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t n = rhs.attr("size")(1).cast<std::int64_t>();
    if (k != rhs_k) {
        throw std::invalid_argument("sgemm: lhs.shape[1] must equal rhs.shape[0]");
    }

    py::object output = make_empty_tensor({m, n}, lhs.attr("device"), "float32");
    cudaStream_t stream = current_cuda_stream(lhs);

    cudaError_t status = cudaSuccess;
    if (algo == "naive") {
        status = wgkernel::cuda::sgemm(
            tensor_data_ptr<float>(lhs),
            tensor_data_ptr<float>(rhs),
            tensor_data_ptr<float>(output),
            m, n, k, stream);
    } else if (algo == "tiled") {
        status = wgkernel::cuda::sgemm_tiled(
            tensor_data_ptr<float>(lhs),
            tensor_data_ptr<float>(rhs),
            tensor_data_ptr<float>(output),
            m, n, k, stream);
    } else {
        throw std::invalid_argument("Unsupported sgemm algo on CUDA backend: " + algo);
    }

    check_cuda_status(status, ("sgemm(" + algo + ")").c_str());
    return output;
}

py::object py_batched_sgemm(const py::object& lhs_obj, const py::object& rhs_obj) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", true, "float32", 3);
    const py::object rhs = require_tensor(rhs_obj, "rhs", true, "float32", 3);
    require_same_device(lhs, rhs, "batched_sgemm");

    const std::int64_t batch = lhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t m = lhs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t k = lhs.attr("size")(2).cast<std::int64_t>();
    const std::int64_t rhs_b = rhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t rhs_k = rhs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t n = rhs.attr("size")(2).cast<std::int64_t>();
    if (batch != rhs_b || k != rhs_k) {
        throw std::invalid_argument("batched_sgemm: incompatible batch or inner dimensions");
    }

    py::object output = make_empty_tensor({batch, m, n}, lhs.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::batched_sgemm(
        tensor_data_ptr<float>(lhs),
        tensor_data_ptr<float>(rhs),
        tensor_data_ptr<float>(output),
        batch, m, n, k,
        current_cuda_stream(lhs));
    check_cuda_status(status, "batched_sgemm");
    return output;
}

py::object py_hgemm(const py::object& lhs_obj, const py::object& rhs_obj) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", true, "float16", 2);
    const py::object rhs = require_tensor(rhs_obj, "rhs", true, "float16", 2);
    require_same_device(lhs, rhs, "hgemm");

    const std::int64_t m = lhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k = lhs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t rhs_k = rhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t n = rhs.attr("size")(1).cast<std::int64_t>();
    if (k != rhs_k) {
        throw std::invalid_argument("hgemm: lhs.shape[1] must equal rhs.shape[0]");
    }

    py::object output = make_empty_tensor({m, n}, lhs.attr("device"), "float16");
    const cudaError_t status = wgkernel::cuda::hgemm(
        tensor_data_ptr<void>(lhs),
        tensor_data_ptr<void>(rhs),
        tensor_data_ptr<void>(output),
        m, n, k,
        current_cuda_stream(lhs));
    check_cuda_status(status, "hgemm");
    return output;
}

py::object py_sgemv(const py::object& mat_obj, const py::object& vec_obj) {
    const py::object mat = require_tensor(mat_obj, "mat", true, "float32", 2);
    const py::object vec = require_tensor(vec_obj, "vec", true, "float32", 1);
    require_same_device(mat, vec, "sgemv");

    const std::int64_t m = mat.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k = mat.attr("size")(1).cast<std::int64_t>();
    if (vec.attr("size")(0).cast<std::int64_t>() != k) {
        throw std::invalid_argument("sgemv: mat.shape[1] must equal vec.shape[0]");
    }

    py::object output = make_empty_tensor({m}, mat.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::sgemv(
        tensor_data_ptr<float>(mat),
        tensor_data_ptr<float>(vec),
        tensor_data_ptr<float>(output),
        m, k,
        current_cuda_stream(mat));
    check_cuda_status(status, "sgemv");
    return output;
}

py::object py_batched_sgemv(const py::object& mat_obj, const py::object& vec_obj) {
    const py::object mat = require_tensor(mat_obj, "mat", true, "float32", 3);
    const py::object vec = require_tensor(vec_obj, "vec", true, "float32", 2);
    require_same_device(mat, vec, "batched_sgemv");

    const std::int64_t batch = mat.attr("size")(0).cast<std::int64_t>();
    const std::int64_t m = mat.attr("size")(1).cast<std::int64_t>();
    const std::int64_t k = mat.attr("size")(2).cast<std::int64_t>();
    if (vec.attr("size")(0).cast<std::int64_t>() != batch ||
        vec.attr("size")(1).cast<std::int64_t>() != k) {
        throw std::invalid_argument("batched_sgemv: vec shape must match [batch, k]");
    }

    py::object output = make_empty_tensor({batch, m}, mat.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::batched_sgemv(
        tensor_data_ptr<float>(mat),
        tensor_data_ptr<float>(vec),
        tensor_data_ptr<float>(output),
        batch, m, k,
        current_cuda_stream(mat));
    check_cuda_status(status, "batched_sgemv");
    return output;
}

}  // namespace

void register_matrix_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def("sgemm", &py_sgemm, "lhs"_a, "rhs"_a, "algo"_a = "naive", "Float32 GEMM: lhs[M,K] @ rhs[K,N]");
    m.def("batched_sgemm", &py_batched_sgemm, "lhs"_a, "rhs"_a, "Batched float32 GEMM: [B,M,K] @ [B,K,N]");
    m.def("hgemm", &py_hgemm, "lhs"_a, "rhs"_a, "Float16 GEMM with fp32 accumulation");
    m.def("sgemv", &py_sgemv, "mat"_a, "vec"_a, "Float32 GEMV: mat[M,K] @ vec[K]");
    m.def("batched_sgemv", &py_batched_sgemv, "mat"_a, "vec"_a, "Batched float32 GEMV: [B,M,K] @ [B,K]");

    ops.insert(ops.end(), {"sgemm", "batched_sgemm", "hgemm", "sgemv", "batched_sgemv"});
}

}  // namespace wgkernel::py_bindings
