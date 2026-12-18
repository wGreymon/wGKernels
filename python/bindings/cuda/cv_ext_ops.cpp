#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/convolution.hpp"
#include "cuda/fused_ops.hpp"
#include "cuda/quantization.hpp"
#include "cuda/resize.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_conv2d_nchw(
    const py::object& input_obj,
    const py::object& weight_obj,
    const py::object& bias_obj,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    const int dilation_h,
    const int dilation_w,
    const int groups,
    const std::string& algo) {
    const Conv2dParams p = validate_conv2d(
        input_obj, weight_obj, bias_obj, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, true);
    py::object output = make_empty_tensor({p.n, p.c_out, p.h_out, p.w_out}, p.input.attr("device"), "float32");

    const float* in_ptr = tensor_data_ptr<float>(p.input);
    const float* w_ptr = tensor_data_ptr<float>(p.weight);
    const float* b_ptr = p.bias.is_none() ? nullptr : tensor_data_ptr<float>(p.bias);
    float* out_ptr = tensor_data_ptr<float>(output);
    cudaStream_t stream = current_cuda_stream(p.input);

    cudaError_t status = cudaSuccess;
    if (algo == "naive") {
        status = wgkernel::cuda::conv2d_nchw(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "im2col_gemm") {
        status = wgkernel::cuda::conv2d_nchw_im2col_gemm(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "direct_tiled") {
        status = wgkernel::cuda::conv2d_nchw_direct_tiled(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "implicit_gemm") {
        status = wgkernel::cuda::conv2d_nchw_implicit_gemm(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else {
        throw std::invalid_argument("Unsupported conv2d_nchw algo on CUDA backend: " + algo);
    }

    check_cuda_status(status, ("conv2d_nchw(" + algo + ")").c_str());
    return output;
}

py::object py_resize2d_nearest_nchw(
    const py::object& input_obj,
    const std::int64_t out_h,
    const std::int64_t out_w) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 4);
    const std::int64_t n = input.attr("size")(0).cast<std::int64_t>();
    const std::int64_t c = input.attr("size")(1).cast<std::int64_t>();
    const std::int64_t in_h = input.attr("size")(2).cast<std::int64_t>();
    const std::int64_t in_w = input.attr("size")(3).cast<std::int64_t>();
    if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("resize2d_nearest_nchw: all dimensions must be positive");
    }

    py::object output = make_empty_tensor({n, c, out_h, out_w}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::resize2d_nearest_nchw(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n, c, in_h, in_w, out_h, out_w,
        current_cuda_stream(input));
    check_cuda_status(status, "resize2d_nearest_nchw");
    return output;
}

py::object py_resize2d_bilinear_nchw(
    const py::object& input_obj,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const bool align_corners) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 4);
    const std::int64_t n = input.attr("size")(0).cast<std::int64_t>();
    const std::int64_t c = input.attr("size")(1).cast<std::int64_t>();
    const std::int64_t in_h = input.attr("size")(2).cast<std::int64_t>();
    const std::int64_t in_w = input.attr("size")(3).cast<std::int64_t>();
    if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("resize2d_bilinear_nchw: all dimensions must be positive");
    }

    py::object output = make_empty_tensor({n, c, out_h, out_w}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::resize2d_bilinear_nchw(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n, c, in_h, in_w, out_h, out_w,
        align_corners,
        current_cuda_stream(input));
    check_cuda_status(status, "resize2d_bilinear_nchw");
    return output;
}

py::object py_grid_sample_nchw(
    const py::object& input_obj,
    const py::object& grid_obj,
    const bool align_corners) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 4);
    const py::object grid = require_tensor(grid_obj, "grid", true, "float32", 4);
    require_same_device(input, grid, "grid_sample_nchw");

    const std::int64_t n = input.attr("size")(0).cast<std::int64_t>();
    const std::int64_t c = input.attr("size")(1).cast<std::int64_t>();
    const std::int64_t in_h = input.attr("size")(2).cast<std::int64_t>();
    const std::int64_t in_w = input.attr("size")(3).cast<std::int64_t>();
    const std::int64_t out_h = grid.attr("size")(1).cast<std::int64_t>();
    const std::int64_t out_w = grid.attr("size")(2).cast<std::int64_t>();

    if (grid.attr("size")(0).cast<std::int64_t>() != n || grid.attr("size")(3).cast<std::int64_t>() != 2) {
        throw std::invalid_argument("grid_sample_nchw: grid must have shape [N, H_out, W_out, 2]");
    }
    if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("grid_sample_nchw: all dimensions must be positive");
    }

    py::object output = make_empty_tensor({n, c, out_h, out_w}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::grid_sample_nchw(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(grid),
        tensor_data_ptr<float>(output),
        n, c, in_h, in_w, out_h, out_w,
        align_corners,
        current_cuda_stream(input));
    check_cuda_status(status, "grid_sample_nchw");
    return output;
}

py::object py_nms_2d(
    const py::object& boxes_obj,
    const py::object& scores_obj,
    const double iou_threshold) {
    const py::object boxes = require_tensor(boxes_obj, "boxes", true, "float32", 2);
    const py::object scores = require_tensor(scores_obj, "scores", true, "float32", 1);
    require_same_device(boxes, scores, "nms_2d");

    const std::int64_t num_boxes = boxes.attr("size")(0).cast<std::int64_t>();
    if (boxes.attr("size")(1).cast<std::int64_t>() != 4 ||
        scores.attr("size")(0).cast<std::int64_t>() != num_boxes ||
        iou_threshold < 0.0) {
        throw std::invalid_argument("nms_2d: boxes must be [N, 4], scores [N], iou_threshold >= 0");
    }

    py::object kept_indices = make_empty_tensor({num_boxes}, boxes.attr("device"), "int64");
    py::object num_kept = make_empty_tensor({1}, boxes.attr("device"), "int64");
    const std::size_t ws_bytes = wgkernel::cuda::nms_2d_workspace_size(num_boxes);
    py::object workspace = make_cuda_workspace(ws_bytes, boxes);
    void* ws_ptr = ws_bytes > 0 ? static_cast<void*>(tensor_data_ptr<std::uint8_t>(workspace)) : nullptr;

    const cudaError_t status = wgkernel::cuda::nms_2d(
        tensor_data_ptr<float>(boxes),
        tensor_data_ptr<float>(scores),
        tensor_data_ptr<std::int64_t>(kept_indices),
        tensor_data_ptr<std::int64_t>(num_kept),
        ws_ptr,
        ws_bytes,
        num_boxes,
        static_cast<float>(iou_threshold),
        current_cuda_stream(boxes));
    check_cuda_status(status, "nms_2d");

    const std::int64_t kept_count = num_kept.attr("item")().cast<std::int64_t>();
    return kept_indices.attr("narrow")(0, 0, kept_count).attr("contiguous")();
}

py::object py_quantize_per_tensor_int8(const py::object& input_obj, const double scale) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    if (scale <= 0.0) {
        throw std::invalid_argument("quantize_per_tensor_int8: scale must be positive");
    }
    py::object output = make_empty_tensor(tensor_shape(input), input.attr("device"), "int8");
    const cudaError_t status = wgkernel::cuda::quantize_per_tensor_int8(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<std::int8_t>(output),
        tensor_numel(input),
        static_cast<float>(scale),
        current_cuda_stream(input));
    check_cuda_status(status, "quantize_per_tensor_int8");
    return output;
}

py::object py_dequantize_per_tensor_int8(const py::object& input_obj, const double scale) {
    const py::object input = require_tensor(input_obj, "input", true, "int8");
    if (scale <= 0.0) {
        throw std::invalid_argument("dequantize_per_tensor_int8: scale must be positive");
    }
    py::object output = make_empty_tensor(tensor_shape(input), input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::dequantize_per_tensor_int8(
        tensor_data_ptr<std::int8_t>(input),
        tensor_data_ptr<float>(output),
        tensor_numel(input),
        static_cast<float>(scale),
        current_cuda_stream(input));
    check_cuda_status(status, "dequantize_per_tensor_int8");
    return output;
}

py::tuple py_quantize_per_token_int8(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 2);
    const std::int64_t num_tokens = input.attr("size")(0).cast<std::int64_t>();
    const std::int64_t hidden_dim = input.attr("size")(1).cast<std::int64_t>();
    if (num_tokens <= 0 || hidden_dim <= 0) {
        throw std::invalid_argument("quantize_per_token_int8: input shape must be positive");
    }
    py::object output = make_empty_tensor({num_tokens, hidden_dim}, input.attr("device"), "int8");
    py::object scales = make_empty_tensor({num_tokens}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::quantize_per_token_int8(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<std::int8_t>(output),
        tensor_data_ptr<float>(scales),
        num_tokens,
        hidden_dim,
        current_cuda_stream(input));
    check_cuda_status(status, "quantize_per_token_int8");
    return py::make_tuple(output, scales);
}

py::object py_w8a8_gemm(
    const py::object& act_int8_obj,
    const py::object& weight_int8_obj,
    const py::object& act_scales_obj,
    const py::object& weight_scales_obj) {
    const py::object act_int8 = require_tensor(act_int8_obj, "act_int8", true, "int8", 2);
    const py::object weight_int8 = require_tensor(weight_int8_obj, "weight_int8", true, "int8", 2);
    const py::object act_scales = require_tensor(act_scales_obj, "act_scales", true, "float32", 1);
    const py::object weight_scales = require_tensor(weight_scales_obj, "weight_scales", true, "float32", 1);

    require_same_device(act_int8, weight_int8, "w8a8_gemm");
    require_same_device(act_int8, act_scales, "w8a8_gemm");
    require_same_device(act_int8, weight_scales, "w8a8_gemm");

    const std::int64_t m = act_int8.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k = act_int8.attr("size")(1).cast<std::int64_t>();
    const std::int64_t n = weight_int8.attr("size")(0).cast<std::int64_t>();
    if (weight_int8.attr("size")(1).cast<std::int64_t>() != k ||
        act_scales.attr("size")(0).cast<std::int64_t>() != m ||
        weight_scales.attr("size")(0).cast<std::int64_t>() != n) {
        throw std::invalid_argument("w8a8_gemm: shape mismatch across act [M,K], weight [N,K], scales [M], [N]");
    }

    py::object output = make_empty_tensor({m, n}, act_int8.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::w8a8_gemm(
        tensor_data_ptr<std::int8_t>(act_int8),
        tensor_data_ptr<std::int8_t>(weight_int8),
        tensor_data_ptr<float>(act_scales),
        tensor_data_ptr<float>(weight_scales),
        tensor_data_ptr<float>(output),
        m, n, k,
        current_cuda_stream(act_int8));
    check_cuda_status(status, "w8a8_gemm");
    return output;
}

py::object py_w8a16_gemv(
    const py::object& x_fp16_obj,
    const py::object& weight_int8_obj,
    const py::object& weight_scales_obj) {
    const py::object x_fp16 = require_tensor(x_fp16_obj, "x_fp16", true, "float16", 1);
    const py::object weight_int8 = require_tensor(weight_int8_obj, "weight_int8", true, "int8", 2);
    const py::object weight_scales = require_tensor(weight_scales_obj, "weight_scales", true, "float32", 1);

    require_same_device(x_fp16, weight_int8, "w8a16_gemv");
    require_same_device(x_fp16, weight_scales, "w8a16_gemv");

    const std::int64_t k = x_fp16.attr("size")(0).cast<std::int64_t>();
    const std::int64_t n = weight_int8.attr("size")(0).cast<std::int64_t>();
    if (weight_int8.attr("size")(1).cast<std::int64_t>() != k ||
        weight_scales.attr("size")(0).cast<std::int64_t>() != n) {
        throw std::invalid_argument("w8a16_gemv: shape mismatch across x [K], weight [N,K], weight_scales [N]");
    }

    py::object output = make_empty_tensor({n}, x_fp16.attr("device"), "float16");
    const cudaError_t status = wgkernel::cuda::w8a16_gemv(
        tensor_data_ptr<void>(x_fp16),
        tensor_data_ptr<std::int8_t>(weight_int8),
        tensor_data_ptr<float>(weight_scales),
        tensor_data_ptr<void>(output),
        n, k,
        current_cuda_stream(x_fp16));
    check_cuda_status(status, "w8a16_gemv");
    return output;
}

py::object py_fused_swiglu(const py::object& gate_obj, const py::object& up_obj) {
    const py::object gate = require_tensor(gate_obj, "gate", true, "float32");
    const py::object up = require_tensor(up_obj, "up", true, "float32");
    require_same_device(gate, up, "fused_swiglu");
    require_same_shape(gate, up, "fused_swiglu");

    py::object output = make_empty_like(gate);
    const cudaError_t status = wgkernel::cuda::fused_swiglu(
        tensor_data_ptr<float>(gate),
        tensor_data_ptr<float>(up),
        tensor_data_ptr<float>(output),
        tensor_numel(gate),
        current_cuda_stream(gate));
    check_cuda_status(status, "fused_swiglu");
    return output;
}

py::tuple py_fused_residual_rmsnorm(
    const py::object& input_obj,
    const py::object& residual_obj,
    const py::object& weight_obj,
    const double eps) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    const py::object residual = require_tensor(residual_obj, "residual", true, "float32");
    const py::object weight = require_tensor(weight_obj, "weight", true, "float32", 1);
    require_same_device(input, residual, "fused_residual_rmsnorm");
    require_same_device(input, weight, "fused_residual_rmsnorm");
    require_same_shape(input, residual, "fused_residual_rmsnorm");

    const std::vector<std::int64_t> shape = tensor_shape(input);
    const std::int64_t hidden_dim = shape.back();
    if (weight.attr("size")(0).cast<std::int64_t>() != hidden_dim || eps <= 0.0) {
        throw std::invalid_argument("fused_residual_rmsnorm: weight length must equal input.size(-1) and eps > 0");
    }
    const std::int64_t num_rows = tensor_numel(input) / hidden_dim;

    py::object output = make_empty_like(input);
    py::object updated_residual = make_empty_like(input);
    const cudaError_t status = wgkernel::cuda::fused_residual_rmsnorm(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(residual),
        tensor_data_ptr<float>(weight),
        tensor_data_ptr<float>(output),
        tensor_data_ptr<float>(updated_residual),
        num_rows,
        hidden_dim,
        static_cast<float>(eps),
        current_cuda_stream(input));
    check_cuda_status(status, "fused_residual_rmsnorm");
    return py::make_tuple(output, updated_residual);
}

template <cudaError_t (*Fn)(const float*, const float*, float*, std::int64_t, std::int64_t, std::int64_t, cudaStream_t)>
py::object run_fused_bias_act(const py::object& input_obj, const py::object& bias_obj, const char* op_name) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    const py::object bias = require_tensor(bias_obj, "bias", true, "float32", 1);
    require_same_device(input, bias, op_name);

    const std::vector<std::int64_t> shape = tensor_shape(input);
    std::int64_t outer_size = 0;
    std::int64_t channels = 0;
    std::int64_t inner_size = 0;
    if (shape.size() == 2) {
        outer_size = shape[0];
        channels = shape[1];
        inner_size = 1;
    } else if (shape.size() == 4) {
        outer_size = shape[0];
        channels = shape[1];
        inner_size = shape[2] * shape[3];
    } else {
        throw std::invalid_argument(std::string(op_name) + ": input must be 2D [M, C] or 4D [N, C, H, W]");
    }
    if (bias.attr("size")(0).cast<std::int64_t>() != channels) {
        throw std::invalid_argument(std::string(op_name) + ": bias length must equal channel dimension");
    }

    py::object output = make_empty_like(input);
    const cudaError_t status = Fn(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(bias),
        tensor_data_ptr<float>(output),
        outer_size,
        channels,
        inner_size,
        current_cuda_stream(input));
    check_cuda_status(status, op_name);
    return output;
}

py::object py_fused_bias_relu(const py::object& input_obj, const py::object& bias_obj) {
    return run_fused_bias_act<&wgkernel::cuda::fused_bias_relu>(input_obj, bias_obj, "fused_bias_relu");
}

py::object py_fused_bias_gelu(const py::object& input_obj, const py::object& bias_obj) {
    return run_fused_bias_act<&wgkernel::cuda::fused_bias_gelu>(input_obj, bias_obj, "fused_bias_gelu");
}

py::object py_fused_conv2d_bias_silu(
    const py::object& input_obj,
    const py::object& weight_obj,
    const py::object& bias_obj,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    const int dilation_h,
    const int dilation_w,
    const int groups) {
    const Conv2dParams p = validate_conv2d(
        input_obj, weight_obj, bias_obj, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, true);
    py::object output = make_empty_tensor({p.n, p.c_out, p.h_out, p.w_out}, p.input.attr("device"), "float32");

    const float* b_ptr = p.bias.is_none() ? nullptr : tensor_data_ptr<float>(p.bias);
    const cudaError_t status = wgkernel::cuda::fused_conv2d_bias_silu(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.weight),
        b_ptr,
        tensor_data_ptr<float>(output),
        p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups,
        current_cuda_stream(p.input));
    check_cuda_status(status, "fused_conv2d_bias_silu");
    return output;
}

}  // namespace

void register_cv_and_ext_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def(
        "conv2d_nchw",
        &py_conv2d_nchw,
        "input"_a,
        "weight"_a,
        "bias"_a = py::none(),
        "stride_h"_a = 1,
        "stride_w"_a = 1,
        "pad_h"_a = 0,
        "pad_w"_a = 0,
        "dilation_h"_a = 1,
        "dilation_w"_a = 1,
        "groups"_a = 1,
        "algo"_a = "naive",
        "Conv2d NCHW over CUDA float32 tensors");
    m.def(
        "resize2d_nearest_nchw",
        &py_resize2d_nearest_nchw,
        "input"_a,
        "out_h"_a,
        "out_w"_a,
        "Nearest-neighbor 2D image resize (NCHW)");
    m.def(
        "resize2d_bilinear_nchw",
        &py_resize2d_bilinear_nchw,
        "input"_a,
        "out_h"_a,
        "out_w"_a,
        "align_corners"_a = false,
        "Bilinear 2D image resize (NCHW)");
    m.def(
        "grid_sample_nchw",
        &py_grid_sample_nchw,
        "input"_a,
        "grid"_a,
        "align_corners"_a = false,
        "Bilinear grid sampling with zero padding (NCHW)");
    m.def(
        "nms_2d",
        &py_nms_2d,
        "boxes"_a,
        "scores"_a,
        "iou_threshold"_a = 0.5,
        "2D greedy Non-Maximum Suppression returning kept indices");
    ops.insert(
        ops.end(),
        {"conv2d_nchw", "resize2d_nearest_nchw", "resize2d_bilinear_nchw", "grid_sample_nchw", "nms_2d",
         "quantize_per_tensor_int8", "dequantize_per_tensor_int8", "quantize_per_token_int8",
         "w8a8_gemm", "w8a16_gemv",
         "fused_swiglu", "fused_residual_rmsnorm", "fused_bias_relu", "fused_bias_gelu", "fused_conv2d_bias_silu"});
    m.def("fused_swiglu", &py_fused_swiglu, "gate"_a, "up"_a, "Fused SiLU(gate) * up");
    m.def(
        "fused_residual_rmsnorm",
        &py_fused_residual_rmsnorm,
        "input"_a,
        "residual"_a,
        "weight"_a,
        "eps"_a = 1e-6,
        "Fused Residual Add + RMSNorm returning (norm_output, updated_residual)");
    m.def("fused_bias_relu", &py_fused_bias_relu, "input"_a, "bias"_a, "Fused Bias Add + ReLU over 2D/4D inputs");
    m.def("fused_bias_gelu", &py_fused_bias_gelu, "input"_a, "bias"_a, "Fused Bias Add + exact GELU over 2D/4D inputs");
    m.def(
        "fused_conv2d_bias_silu",
        &py_fused_conv2d_bias_silu,
        "input"_a,
        "weight"_a,
        "bias"_a = py::none(),
        "stride_h"_a = 1,
        "stride_w"_a = 1,
        "pad_h"_a = 0,
        "pad_w"_a = 0,
        "dilation_h"_a = 1,
        "dilation_w"_a = 1,
        "groups"_a = 1,
        "Fused Conv2d NCHW + optional Bias + SiLU");
    m.def(
        "quantize_per_tensor_int8",
        &py_quantize_per_tensor_int8,
        "input"_a,
        "scale"_a,
        "Symmetric per-tensor INT8 quantization");
    m.def(
        "dequantize_per_tensor_int8",
        &py_dequantize_per_tensor_int8,
        "input"_a,
        "scale"_a,
        "Symmetric per-tensor INT8 dequantization to float32");
    m.def(
        "quantize_per_token_int8",
        &py_quantize_per_token_int8,
        "input"_a,
        "Dynamic per-token symmetric INT8 quantization returning (int8_tensor, scales)");
    m.def(
        "w8a8_gemm",
        &py_w8a8_gemm,
        "act_int8"_a,
        "weight_int8"_a,
        "act_scales"_a,
        "weight_scales"_a,
        "W8A8 INT8 GEMM (act[M,K] @ weight[N,K]^T) with per-token and per-channel dequantization");
    m.def(
        "w8a16_gemv",
        &py_w8a16_gemv,
        "x_fp16"_a,
        "weight_int8"_a,
        "weight_scales"_a,
        "W8A16 weight-only INT8 GEMV (x_fp16[K] @ weight_int8[N,K]^T)");
}

}  // namespace wgkernel::py_bindings
