#pragma once

#include "container/tensor/tensor.hpp"
#include "container/tensor/tensorview.hpp"
#include "container/tensor/tensor_utils.hpp"

#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <omp.h>

#ifdef USE_SYCL
#include "container/tensor/tensor_ops_sycl_misc.hpp"
#include "container/tensor/tensor_ops_sycl_nn.hpp"
#endif

#ifdef USE_CUDA
#include "container/tensor/tensor_ops_cuda_misc.hpp"
#include "container/tensor/tensor_ops_cuda_nn.hpp"
#endif

namespace tensor {


template<typename T>
Tensor<T> broadcast_to(const Tensor<T>& src, const std::vector<size_t>& target_shape) {
#ifdef USE_SYCL
	if (src.device().type == dcz::DeviceType::SYCL) {
		if (src.get_shape() == target_shape) return src;
		return broadcast_to_sycl(src, target_shape);
	}
#endif
#ifdef USE_CUDA
	if (src.device().type == dcz::DeviceType::CUDA) {
		if (src.get_shape() == target_shape) return src;
		return broadcast_to_cuda(src, target_shape);
	}
#endif

	const auto& src_shape = src.get_shape();
	const auto& src_strides = src.get_strides();

	size_t ndim_src = src_shape.size();
	size_t ndim_target = target_shape.size();

	std::vector<size_t> padded_shape = src_shape;
	std::vector<size_t> padded_strides = src_strides;

	if (ndim_src < ndim_target) {
		size_t diff = ndim_target - ndim_src;
		padded_shape.insert(padded_shape.begin(), diff, 1);
		padded_strides.insert(padded_strides.begin(), diff, 0);
	}

	std::vector<size_t> new_strides(ndim_target);
	for (size_t i = 0; i < ndim_target; i++) {
//		std::cout << "padded_shape[i]: " << padded_shape[i] << std::endl;
//		std::cout << "target_shape[i]: " << target_shape[i] << std::endl;
		if (padded_shape[i] == target_shape[i])
			new_strides[i] = padded_strides[i];
		else if (padded_shape[i] == 1) 
			new_strides[i] = 0;
		else
			throw std::runtime_error("broadcast_to: shape mismatch at dim " + std::to_string(i));
	}

	auto view = std::make_shared<TensorView<T>>(
			target_shape,
			src.shared_data(),
			new_strides,
			src.get_offset()
			);

	Tensor<T> result(view);
	return result;
}


template<typename T>
Tensor<T> sum_to(const Tensor<T>& src, const std::vector<size_t>& target_shape) {

	const auto& src_shape = src.get_shape();

	size_t ndim_src = src_shape.size();
	size_t ndim_target = target_shape.size();

	if (ndim_src < ndim_target)
		throw std::runtime_error("sum_to: target shape has more dimensions than source.");

	std::vector<int> reduce_axes;
	size_t leading = ndim_src - ndim_target;

	for (size_t i = 0; i < leading; i++)
		reduce_axes.push_back(static_cast<int>(i));

	for (size_t i = 0; i < ndim_target; i++) {
		size_t src_dim = src_shape[leading + i];
		size_t tgt_dim = target_shape[i];
		if (tgt_dim == 1 && src_dim != 1) 
			reduce_axes.push_back(static_cast<int>(leading + i));
		else if (tgt_dim != src_dim && tgt_dim != 1)
			throw std::runtime_error("sum_to: shapes are not broadcast-compatible.");
	}
	
	if (reduce_axes.empty()) 
		return src;

	Tensor<T> summed = src.sum(reduce_axes, true);

	if (summed.get_shape() != target_shape)
		summed = summed.reshape(target_shape);

	return summed;

}

template <typename T>
void add_at(Tensor<T>& gx, 
			const std::vector<size_t>& slices, 
			const Tensor<T>& gy) {

	Tensor<T> view;
	for (size_t idx : slices)
		view = gx[idx];

	auto& gx_data = view.raw_data();
	const auto& gy_data = gy.raw_data();
	size_t offset = view.get_offset();

	for (size_t i = 0; i < gy.size(); ++i)
		gx_data[offset + i] += gy_data[i]; 

}

template<typename T>
std::tuple<Tensor<T>, Tensor<T>, std::vector<size_t>> broadcast_binary_operands(
    const Tensor<T>& a, const Tensor<T>& b) {

	std::vector<size_t> shape_a = a.get_shape();
	std::vector<size_t> shape_b = b.get_shape();
	size_t ndim = std::max(shape_a.size(), shape_b.size());

	while (shape_a.size() < ndim) shape_a.insert(shape_a.begin(), 1);
	while (shape_b.size() < ndim) shape_b.insert(shape_b.begin(), 1);

	std::vector<size_t> broadcast_shape(ndim);
	for (size_t i = 0; i < ndim; ++i) {
		if (shape_a[i] == shape_b[i])
			broadcast_shape[i] = shape_a[i];
		else if (shape_a[i] == 1)
			broadcast_shape[i] = shape_b[i];
		else if (shape_b[i] == 1)
			broadcast_shape[i] = shape_a[i];
		else
			throw std::runtime_error("broadcast_binary_operands: shape mismatch");
	}

	Tensor<T> a_bc = broadcast_to(a, broadcast_shape);
	Tensor<T> b_bc = broadcast_to(b, broadcast_shape);

	return {a_bc, b_bc, broadcast_shape};
}


template<typename T>
Tensor<T> stack(const std::vector<Tensor<T>>& tensors) {
	if (tensors.empty())
		throw std::runtime_error("Cannot stack empty tensor list");

	const auto& base_shape = tensors[0].get_shape();
	size_t batch_size = tensors.size();

	std::vector<size_t> new_shape = { batch_size };
	new_shape.insert(new_shape.end(), base_shape.begin(), base_shape.end());
	
	std::vector<T> stacked_data;

	for (const auto& t : tensors) {
		if (t.get_shape() != base_shape)
			throw std::runtime_error("All tensors must have the same shape to stack");

		const auto& data = t.view_data();
		stacked_data.insert(stacked_data.end(), data.begin(), data.end());
	}

	return Tensor<T>(new_shape, stacked_data);
}


template<typename SrcT, typename DstT>
Tensor<DstT> cast_tensor(const Tensor<SrcT>& src) {
	std::vector<DstT> dst(src.size());

	for (size_t i = 0; i < src.size(); i++)
		dst[i] = static_cast<DstT>(src.raw_data()[i]);

	return Tensor<DstT>(src.get_shape(), dst);
}


template<typename T>
Tensor<T> im2col_array(	const Tensor<T> &img,
						std::pair<size_t, size_t> kernel_size,
						std::pair<size_t, size_t> stride,
						std::pair<size_t, size_t> pad,
						bool to_matrix) {
	std::vector<size_t> shape = img.get_shape();
	size_t N = shape[0];
	size_t C = shape[1];
	size_t H = shape[2];
	size_t W = shape[3];

	size_t KH = kernel_size.first, KW = kernel_size.second;
	size_t SH = stride.first, SW = stride.second;
	size_t PH = pad.first, PW = pad.second;
	size_t OH = get_conv_outsize(H, KH, SH, PH);
	size_t OW = get_conv_outsize(W, KW, SW, PW);

#ifdef USE_SYCL
	if (img.device().type == dcz::DeviceType::SYCL) {
		Tensor<T> col = im2col_sycl(img, KH, KW, SH, SW, PH, PW).reshape({N, C, KH, KW, OH, OW});
		if (to_matrix)
			col = col.transpose({0, 4, 5, 1, 2, 3}).reshape({N * OH * OW, C * KH * KW});
		return col;
	}
#endif
#ifdef USE_CUDA
	if (img.device().type == dcz::DeviceType::CUDA) {
		Tensor<T> col = im2col_cuda(img, KH, KW, SH, SW, PH, PW).reshape({N, C, KH, KW, OH, OW});
		if (to_matrix)
			col = col.transpose({0, 4, 5, 1, 2, 3}).reshape({N * OH * OW, C * KH * KW});
		return col;
	}
#endif

	// Padding is handled by bounds checks instead of copying a padded image.
	Tensor<T> src = img.contiguous();
	const T* ip = src.raw_data().data();
	const size_t CKK = C * KH * KW;

	if (to_matrix) {
		// Write the [N*OH*OW, C*KH*KW] layout directly (no transpose + copy afterwards).
		Tensor<T> col({N * OH * OW, CKK});
		T* cp = col.raw_data().data();

		#pragma omp parallel for collapse(2)
		for (size_t n = 0; n < N; ++n) {
			for (size_t y = 0; y < OH; ++y) {
				for (size_t x = 0; x < OW; ++x) {
					T* row = cp + ((n * OH + y) * OW + x) * CKK;
					for (size_t c = 0; c < C; ++c) {
						const T* img_c = ip + (n * C + c) * H * W;
						for (size_t j = 0; j < KH; ++j) {
							const size_t h_in = y * SH + j;
							const bool h_ok = h_in >= PH && h_in < H + PH;
							T* dst = row + (c * KH + j) * KW;
							for (size_t i = 0; i < KW; ++i) {
								const size_t w_in = x * SW + i;
								dst[i] = (h_ok && w_in >= PW && w_in < W + PW)
									? img_c[(h_in - PH) * W + (w_in - PW)]
									: T{};
							}
						}
					}
				}
			}
		}
		return col;
	}

	// [N, C, KH, KW, OH, OW]
	Tensor<T> col({N, C, KH, KW, OH, OW});
	T* cp = col.raw_data().data();

	#pragma omp parallel for collapse(4)
	for (size_t n = 0; n < N; ++n) {
		for (size_t c = 0; c < C; ++c) {
			for (size_t j = 0; j < KH; ++j) {
				for (size_t i = 0; i < KW; ++i) {
					const T* img_c = ip + (n * C + c) * H * W;
					T* dst = cp + (((n * C + c) * KH + j) * KW + i) * OH * OW;
					for (size_t y = 0; y < OH; ++y) {
						const size_t h_in = y * SH + j;
						T* dst_row = dst + y * OW;
						if (h_in < PH || h_in >= H + PH) {
							std::fill(dst_row, dst_row + OW, T{});
							continue;
						}
						const T* src_row = img_c + (h_in - PH) * W;
						for (size_t x = 0; x < OW; ++x) {
							const size_t w_in = x * SW + i;
							dst_row[x] = (w_in >= PW && w_in < W + PW)
								? src_row[w_in - PW]
								: T{};
						}
					}
				}
			}
		}
	}

	return col;
}


template<typename T>
Tensor<T> col2im_array(	const Tensor<T> &col,
						std::vector<size_t> img_shape,
						std::pair<size_t, size_t> kernel_size,
						std::pair<size_t, size_t> stride,
						std::pair<size_t, size_t> pad,
						bool to_matrix) {
	size_t N = img_shape[0];
	size_t C = img_shape[1];
	size_t H = img_shape[2];
	size_t W = img_shape[3];

	size_t KH = kernel_size.first, KW = kernel_size.second;
	size_t SH = stride.first, SW = stride.second;
	size_t PH = pad.first, PW = pad.second;
	size_t OH = get_conv_outsize(H, KH, SH, PH);
	size_t OW = get_conv_outsize(W, KW, SW, PW);

#ifdef USE_SYCL
	if (col.device().type == dcz::DeviceType::SYCL) {
		Tensor<T> col_arr = to_matrix
			? col.reshape({N, OH, OW, C, KH, KW}).transpose({0, 3, 4, 5, 1, 2})
			: col;
		return col2im_sycl(col_arr, N, C, H, W, KH, KW, SH, SW, PH, PW);
	}
#endif
#ifdef USE_CUDA
	if (col.device().type == dcz::DeviceType::CUDA) {
		Tensor<T> col_arr = to_matrix
			? col.reshape({N, OH, OW, C, KH, KW}).transpose({0, 3, 4, 5, 1, 2})
			: col;
		return col2im_cuda(col_arr, N, C, H, W, KH, KW, SH, SW, PH, PW);
	}
#endif

	// Scatter-add column entries back into the image. Padding positions are
	// skipped by bounds checks instead of accumulating into a padded buffer.
	Tensor<T> src = col.contiguous();
	const T* cp = src.raw_data().data();
	const size_t CKK = C * KH * KW;

	Tensor<T> img({N, C, H, W}, T{});
	T* ip = img.raw_data().data();

	// Windows inside one (n, c) plane overlap, so each plane is accumulated
	// by a single thread; parallelise over planes only.
	#pragma omp parallel for collapse(2)
	for (size_t n = 0; n < N; ++n) {
		for (size_t c = 0; c < C; ++c) {
			T* img_c = ip + (n * C + c) * H * W;
			for (size_t j = 0; j < KH; ++j) {
				for (size_t i = 0; i < KW; ++i) {
					for (size_t y = 0; y < OH; ++y) {
						const size_t h_in = y * SH + j;
						if (h_in < PH || h_in >= H + PH) continue;
						T* img_row = img_c + (h_in - PH) * W;
						for (size_t x = 0; x < OW; ++x) {
							const size_t w_in = x * SW + i;
							if (w_in < PW || w_in >= W + PW) continue;
							const T v = to_matrix
								? cp[((n * OH + y) * OW + x) * CKK + (c * KH + j) * KW + i]
								: cp[(((n * C + c) * KH + j) * KW + i) * OH * OW + y * OW + x];
							img_row[w_in - PW] += v;
						}
					}
				}
			}
		}
	}

	return img;
}

template<typename T>
bool is_allclose(const Tensor<T>& a, const Tensor<T>& b, float rtol, float atol) {
    if (a.get_shape() != b.get_shape())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::abs(a.raw_data()[i] - b.raw_data()[i]);
        float thresh = atol + rtol * std::abs(b.raw_data()[i]);
        if (diff > thresh) return false;
    }
    return true;
}




}
