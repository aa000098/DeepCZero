#pragma once

#include "container/tensor/tensor.hpp"
#include "container/tensor/tensor_functions.hpp"
#include "container/tensor/tensor_utils.hpp"

#include <omp.h>

#ifdef USE_MKL
#include "container/tensor/tensor_ops_mkl.hpp"
#endif

#ifdef USE_SYCL
#include "container/tensor/tensor_ops_sycl.hpp"
#include "container/tensor/tensor_ops_sycl_misc.hpp"
#include "container/tensor/tensor_ops_sycl_reduce.hpp"
#include "container/tensor/tensor_ops_sycl_activation.hpp"
#include "container/tensor/tensor_ops_sycl_nn.hpp"
#endif

#ifdef USE_CUDA
#include "container/tensor/tensor_ops_cuda.hpp"
#include "container/tensor/tensor_ops_cuda_misc.hpp"
#include "container/tensor/tensor_ops_cuda_reduce.hpp"
#include "container/tensor/tensor_ops_cuda_activation.hpp"
#include "container/tensor/tensor_ops_cuda_nn.hpp"
#endif

#ifdef USE_CUDNN
#include "container/tensor/tensor_ops_cudnn.hpp"
#endif

#ifdef USE_DNNL
#include "container/tensor/tensor_ops_dnnl.hpp"
#endif

#include "config/backend_config.hpp"

namespace tensor {

// Naive implementations of element-wise operations

// Generic strided binary element-wise kernel with broadcasting.
// Walks both operands through their (possibly zero) strides directly, so no
// per-element index vector is allocated and no virtual operator() is called.
template<typename T, typename Op>
Tensor<T> binary_elementwise_naive(const Tensor<T>& a, const Tensor<T>& b, Op op) {
	auto operands = broadcast_binary_operands(a, b);
	const Tensor<T>& a_bc = std::get<0>(operands);
	const Tensor<T>& b_bc = std::get<1>(operands);
	const std::vector<size_t> broadcast_shape = std::get<2>(operands);

	Tensor<T> result(broadcast_shape, T{});
	const size_t total = result.size();
	if (total == 0) return result;

	const size_t ndim = broadcast_shape.size();
	const std::vector<size_t> a_strides = a_bc.get_strides();
	const std::vector<size_t> b_strides = b_bc.get_strides();
	const T* a_ptr = a_bc.raw_data().data() + a_bc.get_offset();
	const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();
	T* out = result.raw_data().data();

	if (ndim == 0) {
		out[0] = op(a_ptr[0], b_ptr[0]);
		return result;
	}

	// Fast path: both operands already laid out like the result.
	const std::vector<size_t> contiguous = compute_contiguous_strides(broadcast_shape);
	if (a_strides == contiguous && b_strides == contiguous) {
		#pragma omp parallel for if(total > 65536)
		for (size_t i = 0; i < total; ++i)
			out[i] = op(a_ptr[i], b_ptr[i]);
		return result;
	}

	// General path: innermost dimension is a strided loop, outer dimensions are
	// decomposed once per row (O(ndim) per row, not per element).
	const size_t inner = broadcast_shape[ndim - 1];
	const size_t a_inner_stride = a_strides[ndim - 1];
	const size_t b_inner_stride = b_strides[ndim - 1];
	const size_t rows = total / inner;

	#pragma omp parallel for if(total > 65536)
	for (size_t row = 0; row < rows; ++row) {
		size_t rem = row;
		size_t a_off = 0, b_off = 0;
		for (size_t d = ndim - 1; d-- > 0;) {
			const size_t idx = rem % broadcast_shape[d];
			rem /= broadcast_shape[d];
			a_off += idx * a_strides[d];
			b_off += idx * b_strides[d];
		}
		const T* a_row = a_ptr + a_off;
		const T* b_row = b_ptr + b_off;
		T* o = out + row * inner;
		for (size_t j = 0; j < inner; ++j)
			o[j] = op(a_row[j * a_inner_stride], b_row[j * b_inner_stride]);
	}

	return result;
}

template<typename T>
Tensor<T> add_naive(const Tensor<T>& a, const Tensor<T>& b) {
	return binary_elementwise_naive(a, b, [](T x, T y) { return x + y; });
}

template<typename T>
Tensor<T> sub_naive(const Tensor<T>& a, const Tensor<T>& b) {
	return binary_elementwise_naive(a, b, [](T x, T y) { return x - y; });
}

template<typename T>
Tensor<T> mul_naive(const Tensor<T>& a, const Tensor<T>& b) {
	return binary_elementwise_naive(a, b, [](T x, T y) { return x * y; });
}

template<typename T>
Tensor<T> div_naive(const Tensor<T>& a, const Tensor<T>& b) {
	// The divisor check runs over the (small, strided) divisor view before the
	// kernel so the parallel loop stays exception-free.
	{
		Tensor<T> b_c = b.contiguous();
		const T* p = b_c.raw_data().data() + b_c.get_offset();
		const size_t count = b_c.size();
		for (size_t i = 0; i < count; ++i)
			if (p[i] == T{})
				throw std::runtime_error("Tensor Div: Division by zero");
	}
	return binary_elementwise_naive(a, b, [](T x, T y) { return x / y; });
}

// Dispatcher functions that use MKL when available and shapes match

// Device mismatch check helper
template<typename T>
void check_same_device(const Tensor<T>& a, const Tensor<T>& b) {
	if (a.device() != b.device())
		throw std::runtime_error("Tensors must be on the same device: "
			+ a.device().str() + " vs " + b.device().str());
}

template<typename T>
Tensor<T> add(const Tensor<T>& a, const Tensor<T>& b) {
	check_same_device(a, b);
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		if (a.get_shape() == b.get_shape()) return add_sycl(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_sycl(a, b);
		return add_sycl(a_bc, b_bc);
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		if (a.get_shape() == b.get_shape()) return add_cuda(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_cuda(a, b);
		return add_cuda(a_bc, b_bc);
	}
#endif
#ifdef USE_MKL
	// Use MKL if shapes match (no broadcasting needed)
	if (a.get_shape() == b.get_shape()) {
		if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
			return add_mkl(a, b);
		}
	}
#endif
	return add_naive(a, b);
}

template<typename T>
Tensor<T> sub(const Tensor<T>& a, const Tensor<T>& b) {
	check_same_device(a, b);
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		if (a.get_shape() == b.get_shape()) return sub_sycl(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_sycl(a, b);
		return sub_sycl(a_bc, b_bc);
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		if (a.get_shape() == b.get_shape()) return sub_cuda(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_cuda(a, b);
		return sub_cuda(a_bc, b_bc);
	}
#endif
#ifdef USE_MKL
	if (a.get_shape() == b.get_shape()) {
		if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
			return sub_mkl(a, b);
		}
	}
#endif
	return sub_naive(a, b);
}

template<typename T>
Tensor<T> mul(const Tensor<T>& a, const Tensor<T>& b) {
	check_same_device(a, b);
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		if (a.get_shape() == b.get_shape()) return mul_sycl(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_sycl(a, b);
		return mul_sycl(a_bc, b_bc);
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		if (a.get_shape() == b.get_shape()) return mul_cuda(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_cuda(a, b);
		return mul_cuda(a_bc, b_bc);
	}
#endif
#ifdef USE_MKL
	if (a.get_shape() == b.get_shape()) {
		if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
			return mul_mkl(a, b);
		}
	}
#endif
	return mul_naive(a, b);
}

template<typename T>
Tensor<T> div(const Tensor<T>& a, const Tensor<T>& b) {
	check_same_device(a, b);
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		if (a.get_shape() == b.get_shape()) return div_sycl(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_sycl(a, b);
		return div_sycl(a_bc, b_bc);
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		if (a.get_shape() == b.get_shape()) return div_cuda(a, b);
		auto [a_bc, b_bc, shape] = broadcast_binary_operands_cuda(a, b);
		return div_cuda(a_bc, b_bc);
	}
#endif
#ifdef USE_MKL
	if (a.get_shape() == b.get_shape()) {
		if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
			return div_mkl(a, b);
		}
	}
#endif
	return div_naive(a, b);
}

template<typename T>
Tensor<T> neg(const Tensor<T>& a) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) return neg_sycl(a);
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) return neg_cuda(a);
#endif
	std::vector<T> result_data(a.raw_data());
	for (auto& val : result_data)
		val = -val;

	return Tensor<T>(a.get_shape(), result_data);
}

// inplace
template<typename T>
void add_inplace(Tensor<T>& a, const Tensor<T>& b) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_sycl(b, a.get_shape());
		add_inplace_sycl(a, b_bc);
		return;
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_cuda(b, a.get_shape());
		add_inplace_cuda(a, b_bc);
		return;
	}
#endif
	const std::vector<size_t> shape_a = a.get_shape();
	Tensor<T> b_bc = (shape_a == b.get_shape()) ? b : broadcast_to(b, shape_a);

	const size_t ndim = shape_a.size();
	const size_t total = a.size();
	if (total == 0) return;

	// Walk both tensors through their strides directly (a may be a view,
	// b_bc has stride 0 on broadcast dims). No per-element index vectors.
	const std::vector<size_t> a_strides = a.get_strides();
	const std::vector<size_t> b_strides = b_bc.get_strides();
	T* a_ptr = a.raw_data().data() + a.get_offset();
	const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();

	if (ndim == 0) { a_ptr[0] += b_ptr[0]; return; }

	// Treat the tensor as `rows` runs of length `inner` (the last dim):
	// decompose the coordinate once per row, then stream along the row.
	const size_t inner = shape_a[ndim - 1];
	const size_t a_is = a_strides[ndim - 1];
	const size_t b_is = b_strides[ndim - 1];
	const size_t rows = total / inner;

	#pragma omp parallel for if(total > 65536)
	for (size_t row = 0; row < rows; ++row) {
		size_t rem = row, a_off = 0, b_off = 0;
		for (size_t d = ndim - 1; d-- > 0;) {
			const size_t idx = rem % shape_a[d];
			rem /= shape_a[d];
			a_off += idx * a_strides[d];
			b_off += idx * b_strides[d];
		}
		T* ar = a_ptr + a_off;
		const T* br = b_ptr + b_off;
		for (size_t j = 0; j < inner; ++j)
			ar[j * a_is] += br[j * b_is];
	}
}

template<typename T>
void sub_inplace(Tensor<T>& a, const Tensor<T>& b) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_sycl(b, a.get_shape());
		sub_inplace_sycl(a, b_bc);
		return;
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_cuda(b, a.get_shape());
		sub_inplace_cuda(a, b_bc);
		return;
	}
#endif
	const std::vector<size_t> shape_a = a.get_shape();
	Tensor<T> b_bc = (shape_a == b.get_shape()) ? b : broadcast_to(b, shape_a);

	const size_t ndim = shape_a.size();
	const size_t total = a.size();
	if (total == 0) return;

	const std::vector<size_t> a_strides = a.get_strides();
	const std::vector<size_t> b_strides = b_bc.get_strides();
	T* a_ptr = a.raw_data().data() + a.get_offset();
	const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();

	if (ndim == 0) { a_ptr[0] -= b_ptr[0]; return; }

	const size_t inner = shape_a[ndim - 1];
	const size_t a_is = a_strides[ndim - 1];
	const size_t b_is = b_strides[ndim - 1];
	const size_t rows = total / inner;

	#pragma omp parallel for if(total > 65536)
	for (size_t row = 0; row < rows; ++row) {
		size_t rem = row, a_off = 0, b_off = 0;
		for (size_t d = ndim - 1; d-- > 0;) {
			const size_t idx = rem % shape_a[d];
			rem /= shape_a[d];
			a_off += idx * a_strides[d];
			b_off += idx * b_strides[d];
		}
		T* ar = a_ptr + a_off;
		const T* br = b_ptr + b_off;
		for (size_t j = 0; j < inner; ++j)
			ar[j * a_is] -= br[j * b_is];
	}
}

template<typename T>
void mul_inplace(Tensor<T>& a, const Tensor<T>& b) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_sycl(b, a.get_shape());
		mul_inplace_sycl(a, b_bc);
		return;
	}
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) {
		Tensor<T> b_bc = (a.get_shape() == b.get_shape()) ? b : broadcast_to_cuda(b, a.get_shape());
		mul_inplace_cuda(a, b_bc);
		return;
	}
#endif
	const std::vector<size_t> shape_a = a.get_shape();
	Tensor<T> b_bc = (shape_a == b.get_shape()) ? b : broadcast_to(b, shape_a);

	const size_t ndim = shape_a.size();
	const size_t total = a.size();
	if (total == 0) return;

	const std::vector<size_t> a_strides = a.get_strides();
	const std::vector<size_t> b_strides = b_bc.get_strides();
	T* a_ptr = a.raw_data().data() + a.get_offset();
	const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();

	if (ndim == 0) { a_ptr[0] *= b_ptr[0]; return; }

	const size_t inner = shape_a[ndim - 1];
	const size_t a_is = a_strides[ndim - 1];
	const size_t b_is = b_strides[ndim - 1];
	const size_t rows = total / inner;

	#pragma omp parallel for if(total > 65536)
	for (size_t row = 0; row < rows; ++row) {
		size_t rem = row, a_off = 0, b_off = 0;
		for (size_t d = ndim - 1; d-- > 0;) {
			const size_t idx = rem % shape_a[d];
			rem /= shape_a[d];
			a_off += idx * a_strides[d];
			b_off += idx * b_strides[d];
		}
		T* ar = a_ptr + a_off;
		const T* br = b_ptr + b_off;
		for (size_t j = 0; j < inner; ++j)
			ar[j * a_is] *= br[j * b_is];
	}
}

template<typename T>
void div_inplace(Tensor<T>& a, const Tensor<T>& b) {
	const std::vector<size_t> shape_a = a.get_shape();
	Tensor<T> b_bc = (shape_a == b.get_shape()) ? b : broadcast_to(b, shape_a);

	const size_t ndim = shape_a.size();
	const size_t total = a.size();
	if (total == 0) return;

	// Zero check on the (small, un-broadcast) divisor before the parallel loop.
	{
		Tensor<T> b_c = b.contiguous();
		const T* p = b_c.raw_data().data() + b_c.get_offset();
		for (size_t i = 0, n = b_c.size(); i < n; ++i)
			if (p[i] == static_cast<T>(0))
				throw std::runtime_error("div_inplace: division by zero detected");
	}

	const std::vector<size_t> a_strides = a.get_strides();
	const std::vector<size_t> b_strides = b_bc.get_strides();
	T* a_ptr = a.raw_data().data() + a.get_offset();
	const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();

	if (ndim == 0) { a_ptr[0] /= b_ptr[0]; return; }

	const size_t inner = shape_a[ndim - 1];
	const size_t a_is = a_strides[ndim - 1];
	const size_t b_is = b_strides[ndim - 1];
	const size_t rows = total / inner;

	#pragma omp parallel for if(total > 65536)
	for (size_t row = 0; row < rows; ++row) {
		size_t rem = row, a_off = 0, b_off = 0;
		for (size_t d = ndim - 1; d-- > 0;) {
			const size_t idx = rem % shape_a[d];
			rem /= shape_a[d];
			a_off += idx * a_strides[d];
			b_off += idx * b_strides[d];
		}
		T* ar = a_ptr + a_off;
		const T* br = b_ptr + b_off;
		for (size_t j = 0; j < inner; ++j)
			ar[j * a_is] /= br[j * b_is];
	}
}

// Tensor ⊕ Scalar
template<typename T>
void add_scalar_inplace(Tensor<T>& a, T scalar) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) { add_scalar_inplace_sycl(a, scalar); return; }
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) { add_scalar_inplace_cuda(a, scalar); return; }
#endif
	auto& data = a.raw_data();
	for (auto& val : data)
		val += scalar;
}

// Tensor<T> -= scalar
template<typename T>
void sub_scalar_inplace(Tensor<T>& a, T scalar) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) { sub_scalar_inplace_sycl(a, scalar); return; }
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) { sub_scalar_inplace_cuda(a, scalar); return; }
#endif
	auto& data = a.raw_data();
	for (auto& val : data)
		val -= scalar;
}

template<typename T>
void mul_scalar_inplace(Tensor<T>& a, T scalar) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) { mul_scalar_inplace_sycl(a, scalar); return; }
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) { mul_scalar_inplace_cuda(a, scalar); return; }
#endif
	auto& data = a.raw_data();
	for (auto& val : data)
		val *= scalar;
}

template<typename T>
void div_scalar_inplace(Tensor<T>& a, T scalar) {
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) { div_scalar_inplace_sycl(a, scalar); return; }
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) { div_scalar_inplace_cuda(a, scalar); return; }
#endif
	auto& data = a.raw_data();
	if (scalar == static_cast<T>(0))
		throw std::runtime_error("div_scalar_inplace: division by zero detected");
	for (auto& val : data)
		val /= scalar;
}


// Naive implementations of math functions

template<typename T>
Tensor<T> pow_naive(const Tensor<T>& x, const T scalar) {
	std::vector<T> result_data(x.raw_data());
	const std::vector<T>& x_data = x.raw_data();
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = std::pow(x_data[i], scalar);

	return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> exp_naive(const Tensor<T>& x) {
	std::vector<T> result_data(x.raw_data());
	const std::vector<T>& x_data = x.raw_data();
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = std::exp(x_data[i]);

	return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> log_naive(const Tensor<T>& x) {
    const std::vector<T>& x_data = x.raw_data();
    std::vector<T> result_data(x_data.size());

    for (size_t i = 0; i < x_data.size(); ++i) {
        if (x_data[i] <= static_cast<T>(0))
            throw std::domain_error("log: input must be positive.");
        result_data[i] = std::log(x_data[i]);
    }

    return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> sin_naive(const Tensor<T>& x) {
	std::vector<T> result_data(x.raw_data());
	const std::vector<T>& x_data = x.raw_data();
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = std::sin(x_data[i]);

	return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> cos_naive(const Tensor<T>& x) {
	std::vector<T> result_data(x.raw_data());
	const std::vector<T>& x_data = x.raw_data();
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = std::cos(x_data[i]);

	return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> tanh_naive(const Tensor<T>& x) {
	std::vector<T> result_data(x.raw_data());
	const std::vector<T>& x_data = x.raw_data();
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = std::tanh(x_data[i]);

	return Tensor<T>(x.get_shape(), result_data);
}

template<typename T>
Tensor<T> sigmoid_naive(const Tensor<T>& x) {
	Tensor<T> x_contig = x.contiguous();
	const std::vector<T>& x_data = x_contig.raw_data();
	std::vector<T> result_data(x_data.size());
	#pragma omp parallel for
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = T(1) / (T(1) + std::exp(-x_data[i]));

	return Tensor<T>(x.get_shape(), std::move(result_data));
}

template<typename T>
Tensor<T> silu_naive(const Tensor<T>& x) {
	Tensor<T> x_contig = x.contiguous();
	const std::vector<T>& x_data = x_contig.raw_data();
	std::vector<T> result_data(x_data.size());
	#pragma omp parallel for
	for (size_t i = 0; i < result_data.size(); i++)
		result_data[i] = x_data[i] / (T(1) + std::exp(-x_data[i]));

	return Tensor<T>(x.get_shape(), std::move(result_data));
}

// Dispatcher functions that use MKL when available

template<typename T>
Tensor<T> pow(const Tensor<T>& x, const T scalar) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return pow_sycl(x, scalar);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return pow_cuda(x, scalar);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return pow_mkl(x, scalar);
	}
#endif
	return pow_naive(x, scalar);
}

template<typename T>
Tensor<T> exp(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return exp_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return exp_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return exp_mkl(x);
	}
#endif
	return exp_naive(x);
}

template<typename T>
Tensor<T> log(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return log_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return log_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return log_mkl(x);
	}
#endif
	return log_naive(x);
}

template<typename T>
Tensor<T> sin(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return sin_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return sin_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return sin_mkl(x);
	}
#endif
	return sin_naive(x);
}

template<typename T>
Tensor<T> cos(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return cos_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return cos_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return cos_mkl(x);
	}
#endif
	return cos_naive(x);
}

template<typename T>
Tensor<T> tanh(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return tanh_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return tanh_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		return tanh_mkl(x);
	}
#endif
	return tanh_naive(x);
}

template<typename T>
Tensor<T> sigmoid(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return sigmoid_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return sigmoid_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		if (dcz::BackendConfig::get().use_mkl) return sigmoid_mkl(x);
	}
#endif
	return sigmoid_naive(x);
}

template<typename T>
Tensor<T> silu(const Tensor<T>& x) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return silu_sycl(x);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return silu_cuda(x);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		if (dcz::BackendConfig::get().use_mkl) return silu_mkl(x);
	}
#endif
	return silu_naive(x);
}

// Naive (non-MKL) matrix multiplication implementation
template<typename T>
Tensor<T> dot_naive(const Tensor<T>& a, const Tensor<T>& b) {
	// Fallback to naive implementation
	std::vector<size_t> a_shape = a.get_shape();
	std::vector<size_t> b_shape = b.get_shape();

	// TODO: check dot condition
	if (a_shape.size() < 2 || b_shape.size() < 2)
		throw std::runtime_error("dot: tensors must be at least 2D");


    size_t ndim = std::max(a_shape.size(), b_shape.size());
    while (a_shape.size() < ndim) a_shape.insert(a_shape.begin(), static_cast<size_t>(1));
    while (b_shape.size() < ndim) b_shape.insert(b_shape.begin(), static_cast<size_t>(1));

    // 2. check inner dim compatibility
    size_t M = a_shape[ndim - 2];
    size_t K1 = a_shape[ndim - 1];
    size_t K2 = b_shape[ndim - 2];
    size_t N = b_shape[ndim - 1];

    if (K1 != K2)
        throw std::runtime_error("dot: inner dimensions mismatch");

    // 3. determine broadcasted batch shape
    std::vector<size_t> batch_shape;
    for (size_t i = 0; i < ndim - 2; ++i) {
        if (a_shape[i] == b_shape[i]) batch_shape.push_back(a_shape[i]);
        else if (a_shape[i] == 1)     batch_shape.push_back(b_shape[i]);
        else if (b_shape[i] == 1)     batch_shape.push_back(a_shape[i]);
        else throw std::runtime_error("dot: batch dimension mismatch");
    }

    // 4. final result shape = batch_shape + [M, N]
    std::vector<size_t> result_shape = batch_shape;
	std::vector<size_t> a_bc_shape = batch_shape;
	a_bc_shape.push_back(M);
	a_bc_shape.push_back(K1);

	std::vector<size_t> b_bc_shape = batch_shape;
	b_bc_shape.push_back(K2);
	b_bc_shape.push_back(N);

    // 5. broadcast input tensors
	Tensor<T> a_bc = broadcast_to(a, a_bc_shape);
	Tensor<T> b_bc = broadcast_to(b, b_bc_shape);
    result_shape.push_back(M);
    result_shape.push_back(N);

    // Materialize contiguous operands once so the hot loop works on raw pointers.
    a_bc = a_bc.contiguous();
    b_bc = b_bc.contiguous();

    std::vector<T> result_data(product(result_shape), T{});

    const size_t batch_size = product(batch_shape);
    const size_t K = K1;
    const T* a_ptr = a_bc.raw_data().data() + a_bc.get_offset();
    const T* b_ptr = b_bc.raw_data().data() + b_bc.get_offset();
    T* c_ptr = result_data.data();

    // 6. i-k-j loop order: the innermost loop streams contiguous rows of B and C.
	#pragma omp parallel for collapse(2)
	for (size_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
		for (size_t i = 0; i < M; ++i) {
			const T* a_row = a_ptr + (batch_idx * M + i) * K;
			const T* b_mat = b_ptr + batch_idx * K * N;
			T* c_row = c_ptr + (batch_idx * M + i) * N;
			for (size_t k = 0; k < K; ++k) {
				const T a_ik = a_row[k];
				const T* b_row = b_mat + k * N;
				for (size_t j = 0; j < N; ++j)
					c_row[j] += a_ik * b_row[j];
			}
		}
	}

    return Tensor<T>(result_shape, std::move(result_data));
}

// Main dot function that dispatches to appropriate implementation
template<typename T>
Tensor<T> dot(const Tensor<T>& a, const Tensor<T>& b) {
	check_same_device(a, b);
#ifdef USE_SYCL
	if (a.device().type == dcz::DeviceType::SYCL) return dot_sycl(a, b);
#endif
#ifdef USE_CUDA
	if (a.device().type == dcz::DeviceType::CUDA) return dot_cuda(a, b);
#endif
#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		if (dcz::BackendConfig::get().use_mkl) {
			return dot_mkl(a, b);
		}
	}
#endif
	return dot_naive(a, b);
}

template<typename T>
void gemm_strided_naive(const GemmPlan& plan, const T* a, const T* b, T* c) {
	for (size_t call = 0; call < plan.a_offsets.size(); ++call) {
		const T* a_mat = a + plan.a_offsets[call];
		const T* b_mat = b + plan.b_offsets[call];
		T* c_mat = c + plan.c_offsets[call];
		bool accumulate = plan.accumulate[call];

		#pragma omp parallel for
		for (size_t i = 0; i < plan.M; ++i) {
			T* c_row = c_mat + i * plan.ldc;
			if (!accumulate)
				std::fill(c_row, c_row + plan.N, T{});
			for (size_t k = 0; k < plan.K; ++k) {
				T a_ik = plan.trans_a ? a_mat[k * plan.lda + i] : a_mat[i * plan.lda + k];
				if (plan.trans_b) {
					for (size_t j = 0; j < plan.N; ++j)
						c_row[j] += a_ik * b_mat[j * plan.ldb + k];
				} else {
					const T* b_row = b_mat + k * plan.ldb;
					for (size_t j = 0; j < plan.N; ++j)
						c_row[j] += a_ik * b_row[j];
				}
			}
		}
	}
}

template<typename T>
Tensor<T> tensordot_cpu(const Tensor<T>& a, const Tensor<T>& b, const GemmPlan& plan) {
	Tensor<T> a_contig = a.contiguous();
	Tensor<T> b_contig = b.contiguous();
	const T* a_ptr = a_contig.raw_data().data();
	const T* b_ptr = b_contig.raw_data().data();
	std::vector<T> result(product(plan.out_shape));

#ifdef USE_MKL
	if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
		if (dcz::BackendConfig::get().use_mkl) {
			gemm_strided_mkl(plan, a_ptr, b_ptr, result.data());
			return Tensor<T>(plan.out_shape, std::move(result));
		}
	}
#endif
	gemm_strided_naive(plan, a_ptr, b_ptr, result.data());
	return Tensor<T>(plan.out_shape, std::move(result));
}

template<typename T>
Tensor<T> tensordot(const Tensor<T> &A,
                    const Tensor<T>& B,
                    const std::pair<std::vector<int>, 
							std::vector<int>>& axes) {
    // 1. 분해
    const auto A_shape = A.get_shape();
    const auto B_shape = B.get_shape();
    const size_t A_ndim = A_shape.size();
    const size_t B_ndim = B_shape.size();

    const auto& A_contract_axes = cast_axes(axes.first, A_ndim);
    const auto& B_contract_axes = cast_axes(axes.second, B_ndim);

    if (A_contract_axes.size() != B_contract_axes.size())
        throw std::runtime_error("Axes length mismatch");

    for (size_t i = 0; i < A_contract_axes.size(); ++i) {
        if (A_shape[A_contract_axes[i]] != B_shape[B_contract_axes[i]])
            throw std::runtime_error("Shape mismatch in tensordot axes");
    }

    GemmPlan plan;
    if (make_tensordot_plan(A_shape, B_shape, A_contract_axes, B_contract_axes, plan)) {
        check_same_device(A, B);
#ifdef USE_CUDA
        if (A.device().type == dcz::DeviceType::CUDA)
            return tensordot_cuda(A, B, plan);
#endif
        if (A.is_cpu())
            return tensordot_cpu(A, B, plan);
    }

    // 2. 계산에 사용될 축 외의 남은 축 구하기
    std::vector<size_t> A_free_axes, B_free_axes;
    for (size_t i = 0; i < A_ndim; ++i)
        if (std::find(A_contract_axes.begin(), A_contract_axes.end(), i) == A_contract_axes.end())
            A_free_axes.push_back(i);
    for (size_t i = 0; i < B_ndim; ++i)
        if (std::find(B_contract_axes.begin(), B_contract_axes.end(), i) == B_contract_axes.end())
            B_free_axes.push_back(i);

    // 3. transpose
    std::vector<size_t> A_axes = A_free_axes;
    A_axes.insert(A_axes.end(), A_contract_axes.begin(), A_contract_axes.end());

    std::vector<size_t> B_axes = B_contract_axes;
    B_axes.insert(B_axes.end(), B_free_axes.begin(), B_free_axes.end());

    Tensor<T> A_trans = A.transpose(A_axes).contiguous();
    Tensor<T> B_trans = B.transpose(B_axes).contiguous();

    // 4. reshape
    size_t A_outer = 1, A_inner = 1;
    for (size_t ax : A_free_axes) A_outer *= A_shape[ax];
    for (size_t ax : A_contract_axes) A_inner *= A_shape[ax];

    size_t B_inner = 1, B_outer = 1;
    for (size_t ax : B_contract_axes) B_inner *= B_shape[ax];
    for (size_t ax : B_free_axes) B_outer *= B_shape[ax];

    Tensor<T> A_mat = A_trans.reshape({A_outer, A_inner});
    Tensor<T> B_mat = B_trans.reshape({B_inner, B_outer});

    // 5. 행렬 곱 (A_inner == B_inner)
    Tensor<T> result = dot(A_mat, B_mat); // (A_outer, B_outer)

    // 6. reshape to final shape
    std::vector<size_t> A_free_shape, B_free_shape;
    for (size_t ax : A_free_axes) A_free_shape.push_back(A_shape[ax]);
    for (size_t ax : B_free_axes) B_free_shape.push_back(B_shape[ax]);

    std::vector<size_t> final_shape = A_free_shape;
    final_shape.insert(final_shape.end(), B_free_shape.begin(), B_free_shape.end());

    return result.reshape(final_shape);	
}

template<typename T>
Tensor<T> maximum(const Tensor<T>& input, T scalar) {
#ifdef USE_SYCL
	if (input.device().type == dcz::DeviceType::SYCL) return maximum_sycl(input, scalar);
#endif
#ifdef USE_CUDA
	if (input.device().type == dcz::DeviceType::CUDA) return maximum_cuda(input, scalar);
#endif
	// Read in place: contiguous() is a shallow copy for already-contiguous
	// tensors, and the input is never written to.
	Tensor<T> src = input.contiguous();
	const T* in_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++)
		out_data[i] = std::max(in_data[i], scalar);

	return Tensor<T>(input.get_shape(), std::move(out_data));
}

template<typename T>
Tensor<T> minimum(const Tensor<T>& input, T scalar) {
#ifdef USE_SYCL
	if (input.device().type == dcz::DeviceType::SYCL) return minimum_sycl(input, scalar);
#endif
#ifdef USE_CUDA
	if (input.device().type == dcz::DeviceType::CUDA) return minimum_cuda(input, scalar);
#endif
	Tensor<T> src = input.contiguous();
	const T* in_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++)
		out_data[i] = std::min(in_data[i], scalar);

	return Tensor<T>(input.get_shape(), std::move(out_data));
}

template<typename T>
Tensor<T> abs(const Tensor<T>& input) {
#ifdef USE_SYCL
	if (input.device().type == dcz::DeviceType::SYCL) return abs_sycl(input);
#endif
#ifdef USE_CUDA
	if (input.device().type == dcz::DeviceType::CUDA) return abs_cuda(input);
#endif
	Tensor<T> src = input.contiguous();
	const T* in_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++)
		out_data[i] = std::abs(in_data[i]);

	return Tensor<T>(input.get_shape(), std::move(out_data));
}

template<typename T>
Tensor<T> sign(const Tensor<T>& input) {
#ifdef USE_SYCL
	if (input.device().type == dcz::DeviceType::SYCL) return sign_sycl(input);
#endif
#ifdef USE_CUDA
	if (input.device().type == dcz::DeviceType::CUDA) return sign_cuda(input);
#endif
	Tensor<T> src = input.contiguous();
	const T* in_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++) {
		if (in_data[i] > T(0)) out_data[i] = T(1);
		else if (in_data[i] < T(0)) out_data[i] = T(-1);
		else out_data[i] = T(0);
	}

	return Tensor<T>(input.get_shape(), std::move(out_data));
}

template<typename T>
Tensor<T> clamp(const Tensor<T>& input, T min_val, T max_val) {
#ifdef USE_SYCL
	if (input.device().type == dcz::DeviceType::SYCL) return clamp_sycl(input, min_val, max_val);
#endif
#ifdef USE_CUDA
	if (input.device().type == dcz::DeviceType::CUDA) return clamp_cuda(input, min_val, max_val);
#endif
	Tensor<T> src = input.contiguous();
	const T* in_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++)
		out_data[i] = std::clamp(in_data[i], min_val, max_val);

	return Tensor<T>(input.get_shape(), std::move(out_data));
}

template<typename T>
Tensor<T> greater(const Tensor<T>& x, T scalar) {
#ifdef USE_SYCL
	if (x.device().type == dcz::DeviceType::SYCL) return greater_sycl(x, scalar);
#endif
#ifdef USE_CUDA
	if (x.device().type == dcz::DeviceType::CUDA) return greater_cuda(x, scalar);
#endif
	Tensor<T> src = x.contiguous();
	const T* x_data = src.raw_data().data() + src.get_offset();
	const size_t n = src.size();
	std::vector<T> out_data(n);

	#pragma omp parallel for if(n > 65536)
	for (size_t i = 0; i < n; i++)
		out_data[i] = x_data[i] > scalar ? T(1) : T(0);

	return Tensor<T>(x.get_shape(), std::move(out_data));
}

}
