#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace wgkernel::py_utils {

inline std::vector<std::int64_t> tensor_shape(const py::handle& tensor) {
    std::vector<std::int64_t> shape;
    const py::object shape_obj = tensor.attr("shape");
    shape.reserve(static_cast<std::size_t>(py::len(shape_obj)));
    for (const py::handle dim : shape_obj) {
        shape.push_back(dim.cast<std::int64_t>());
    }
    return shape;
}

inline std::int64_t tensor_numel(const py::handle& tensor) {
    return tensor.attr("numel")().cast<std::int64_t>();
}

template <typename T>
inline T* tensor_data_ptr(const py::handle& tensor) {
    const auto ptr_value = tensor.attr("data_ptr")().cast<std::uintptr_t>();
    return reinterpret_cast<T*>(ptr_value);
}

inline py::object require_tensor(
    const py::object& obj,
    const char* name,
    const bool require_cuda,
    const char* dtype_name,
    const int expected_ndim = -1) {
    const py::module_ torch = py::module_::import("torch");
    const py::object tensor_type = torch.attr("Tensor");

    py::object tensor;
    if (py::isinstance(obj, tensor_type)) {
        tensor = obj;
    } else if (!require_cuda) {
        tensor = torch.attr("as_tensor")(obj);
    } else {
        throw std::invalid_argument(std::string(name) + " must be a torch.Tensor");
    }

    const bool is_cuda = tensor.attr("is_cuda").cast<bool>();
    if (require_cuda && !is_cuda) {
        throw std::invalid_argument(std::string(name) + " must be a CUDA torch.Tensor");
    }
    if (!require_cuda && is_cuda) {
        throw std::invalid_argument(std::string(name) + " must be a CPU torch.Tensor or numpy array");
    }

    if (!tensor.attr("is_contiguous")().cast<bool>()) {
        throw std::invalid_argument(std::string(name) + " must be contiguous");
    }

    const py::object actual_dtype = tensor.attr("dtype");
    const py::object expected_dtype = torch.attr(dtype_name);
    if (!actual_dtype.equal(expected_dtype)) {
        throw std::invalid_argument(std::string(name) + " must have dtype torch." + std::string(dtype_name));
    }

    const int ndim = tensor.attr("dim")().cast<int>();
    if (expected_ndim >= 0 && ndim != expected_ndim) {
        throw std::invalid_argument(
            std::string(name) + " must be a rank-" + std::to_string(expected_ndim) + " tensor");
    }
    if (ndim == 0 || tensor_numel(tensor) <= 0) {
        throw std::invalid_argument(std::string(name) + " must be non-scalar with positive numel");
    }

    return tensor;
}

inline py::object require_optional_tensor(
    const py::object& obj,
    const char* name,
    const bool require_cuda,
    const char* dtype_name,
    const int expected_ndim = -1) {
    if (obj.is_none()) {
        return py::none();
    }
    return require_tensor(obj, name, require_cuda, dtype_name, expected_ndim);
}

inline void require_same_device(const py::handle& a, const py::handle& b, const char* op_name) {
    const py::object dev_a = a.attr("device");
    const py::object dev_b = b.attr("device");
    if (!dev_a.equal(dev_b)) {
        throw std::invalid_argument(std::string(op_name) + ": tensors must be on the same device");
    }
}

inline void require_same_shape(const py::handle& a, const py::handle& b, const char* op_name) {
    if (tensor_shape(a) != tensor_shape(b)) {
        throw std::invalid_argument(std::string(op_name) + ": input shapes must match");
    }
}

inline py::object make_empty_like(const py::handle& tensor) {
    const py::module_ torch = py::module_::import("torch");
    return torch.attr("empty_like")(tensor, "memory_format"_a = torch.attr("contiguous_format"));
}

inline py::object make_empty_tensor(
    const std::vector<std::int64_t>& shape,
    const py::handle& device,
    const char* dtype_name) {
    const py::module_ torch = py::module_::import("torch");
    py::tuple shape_tuple(shape.size());
    for (std::size_t idx = 0; idx < shape.size(); ++idx) {
        shape_tuple[idx] = py::int_(shape[idx]);
    }
    return torch.attr("empty")(shape_tuple, "device"_a = device, "dtype"_a = torch.attr(dtype_name));
}

struct Conv2dParams {
    int n = 0;
    int c_in = 0;
    int h_in = 0;
    int w_in = 0;
    int c_out = 0;
    int k_h = 0;
    int k_w = 0;
    int h_out = 0;
    int w_out = 0;
    py::object input;
    py::object weight;
    py::object bias;
};

inline Conv2dParams validate_conv2d(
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
    const bool require_cuda) {
    Conv2dParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32", 4);
    p.weight = require_tensor(weight_obj, "weight", require_cuda, "float32", 4);
    require_same_device(p.input, p.weight, "conv2d_nchw");

    if (stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0 || groups <= 0) {
        throw std::invalid_argument("conv2d_nchw stride, dilation and groups must be positive");
    }
    if (pad_h < 0 || pad_w < 0) {
        throw std::invalid_argument("conv2d_nchw padding must be non-negative");
    }

    p.n = p.input.attr("size")(0).cast<int>();
    p.c_in = p.input.attr("size")(1).cast<int>();
    p.h_in = p.input.attr("size")(2).cast<int>();
    p.w_in = p.input.attr("size")(3).cast<int>();

    p.c_out = p.weight.attr("size")(0).cast<int>();
    const int c_in_per_group = p.weight.attr("size")(1).cast<int>();
    p.k_h = p.weight.attr("size")(2).cast<int>();
    p.k_w = p.weight.attr("size")(3).cast<int>();

    if (p.c_in % groups != 0 || p.c_out % groups != 0) {
        throw std::invalid_argument("conv2d_nchw input and output channels must be divisible by groups");
    }
    if (c_in_per_group != p.c_in / groups) {
        throw std::invalid_argument("conv2d_nchw weight.shape[1] must equal c_in / groups");
    }

    p.h_out = (p.h_in + 2 * pad_h - dilation_h * (p.k_h - 1) - 1) / stride_h + 1;
    p.w_out = (p.w_in + 2 * pad_w - dilation_w * (p.k_w - 1) - 1) / stride_w + 1;
    if (p.h_out <= 0 || p.w_out <= 0) {
        throw std::invalid_argument("conv2d_nchw output spatial dimensions must be positive");
    }

    p.bias = require_optional_tensor(bias_obj, "bias", require_cuda, "float32", 1);
    if (!p.bias.is_none()) {
        require_same_device(p.input, p.bias, "conv2d_nchw");
        if (p.bias.attr("size")(0).cast<int>() != p.c_out) {
            throw std::invalid_argument("conv2d_nchw bias length must equal c_out");
        }
    }

    return p;
}

struct Pool2dParams {
    int n = 0;
    int c = 0;
    int h_in = 0;
    int w_in = 0;
    int h_out = 0;
    int w_out = 0;
    py::object input;
};

inline Pool2dParams validate_pool2d(
    const py::object& input_obj,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    const bool require_cuda,
    const char* op_name) {
    Pool2dParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32", 4);
    if (k_h <= 0 || k_w <= 0 || stride_h <= 0 || stride_w <= 0) {
        throw std::invalid_argument(std::string(op_name) + " kernel size and stride must be positive");
    }
    if (pad_h < 0 || pad_w < 0) {
        throw std::invalid_argument(std::string(op_name) + " padding must be non-negative");
    }

    p.n = p.input.attr("size")(0).cast<int>();
    p.c = p.input.attr("size")(1).cast<int>();
    p.h_in = p.input.attr("size")(2).cast<int>();
    p.w_in = p.input.attr("size")(3).cast<int>();

    p.h_out = (p.h_in + 2 * pad_h - k_h) / stride_h + 1;
    p.w_out = (p.w_in + 2 * pad_w - k_w) / stride_w + 1;
    if (p.h_out <= 0 || p.w_out <= 0) {
        throw std::invalid_argument(std::string(op_name) + " output shape must be positive");
    }
    return p;
}

struct BatchNormParams {
    int n = 0;
    int c = 0;
    int h = 0;
    int w = 0;
    py::object input;
    py::object scale;
    py::object bias;
};

inline BatchNormParams validate_batchnorm(
    const py::object& input_obj,
    const py::object& scale_obj,
    const py::object& bias_obj,
    const bool require_cuda) {
    BatchNormParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32", 4);
    p.scale = require_tensor(scale_obj, "scale", require_cuda, "float32", 1);
    p.bias = require_tensor(bias_obj, "bias", require_cuda, "float32", 1);
    require_same_device(p.input, p.scale, "batchnorm2d_inference_nchw");
    require_same_device(p.input, p.bias, "batchnorm2d_inference_nchw");

    p.n = p.input.attr("size")(0).cast<int>();
    p.c = p.input.attr("size")(1).cast<int>();
    p.h = p.input.attr("size")(2).cast<int>();
    p.w = p.input.attr("size")(3).cast<int>();

    if (p.scale.attr("size")(0).cast<int>() != p.c || p.bias.attr("size")(0).cast<int>() != p.c) {
        throw std::invalid_argument("batchnorm2d_inference_nchw scale and bias length must equal input channels");
    }
    return p;
}

struct RmsNormParams {
    std::int64_t outer_size = 0;
    std::int64_t hidden_size = 0;
    py::object input;
    py::object weight;
};

inline RmsNormParams validate_rmsnorm(
    const py::object& input_obj,
    const py::object& weight_obj,
    const float eps,
    const bool require_cuda) {
    RmsNormParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32");
    p.weight = require_tensor(weight_obj, "weight", require_cuda, "float32", 1);
    require_same_device(p.input, p.weight, "rmsnorm");

    if (eps < 0.0F) {
        throw std::invalid_argument("rmsnorm eps must be non-negative");
    }

    const std::vector<std::int64_t> shape = tensor_shape(p.input);
    p.hidden_size = shape.back();
    if (tensor_numel(p.weight) != p.hidden_size) {
        throw std::invalid_argument("rmsnorm weight length must equal input.shape[-1]");
    }
    p.outer_size = tensor_numel(p.input) / p.hidden_size;
    return p;
}

struct LayerNormParams {
    std::int64_t outer_size = 0;
    std::int64_t hidden_size = 0;
    py::object input;
    py::object weight;
    py::object bias;
};

inline LayerNormParams validate_layernorm(
    const py::object& input_obj,
    const py::object& weight_obj,
    const py::object& bias_obj,
    const float eps,
    const bool require_cuda) {
    LayerNormParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32");
    if (eps < 0.0F) {
        throw std::invalid_argument("layernorm eps must be non-negative");
    }

    const std::vector<std::int64_t> shape = tensor_shape(p.input);
    p.hidden_size = shape.back();
    p.outer_size = tensor_numel(p.input) / p.hidden_size;

    p.weight = require_optional_tensor(weight_obj, "weight", require_cuda, "float32", 1);
    if (!p.weight.is_none()) {
        require_same_device(p.input, p.weight, "layernorm");
        if (tensor_numel(p.weight) != p.hidden_size) {
            throw std::invalid_argument("layernorm weight length must equal input.shape[-1]");
        }
    }

    p.bias = require_optional_tensor(bias_obj, "bias", require_cuda, "float32", 1);
    if (!p.bias.is_none()) {
        require_same_device(p.input, p.bias, "layernorm");
        if (tensor_numel(p.bias) != p.hidden_size) {
            throw std::invalid_argument("layernorm bias length must equal input.shape[-1]");
        }
    }
    return p;
}

struct GroupNormParams {
    int n = 0;
    int c = 0;
    int h = 0;
    int w = 0;
    py::object input;
    py::object weight;
    py::object bias;
};

inline GroupNormParams validate_groupnorm(
    const py::object& input_obj,
    const int num_groups,
    const py::object& weight_obj,
    const py::object& bias_obj,
    const float eps,
    const bool require_cuda) {
    GroupNormParams p;
    p.input = require_tensor(input_obj, "input", require_cuda, "float32", 4);
    p.n = p.input.attr("size")(0).cast<int>();
    p.c = p.input.attr("size")(1).cast<int>();
    p.h = p.input.attr("size")(2).cast<int>();
    p.w = p.input.attr("size")(3).cast<int>();

    if (num_groups <= 0 || p.c % num_groups != 0 || eps < 0.0F) {
        throw std::invalid_argument("groupnorm requires positive num_groups dividing channels and eps >= 0");
    }

    p.weight = require_optional_tensor(weight_obj, "weight", require_cuda, "float32", 1);
    if (!p.weight.is_none()) {
        require_same_device(p.input, p.weight, "groupnorm");
        if (p.weight.attr("size")(0).cast<int>() != p.c) {
            throw std::invalid_argument("groupnorm weight length must equal input channels");
        }
    }

    p.bias = require_optional_tensor(bias_obj, "bias", require_cuda, "float32", 1);
    if (!p.bias.is_none()) {
        require_same_device(p.input, p.bias, "groupnorm");
        if (p.bias.attr("size")(0).cast<int>() != p.c) {
            throw std::invalid_argument("groupnorm bias length must equal input channels");
        }
    }
    return p;
}

}  // namespace wgkernel::py_utils
