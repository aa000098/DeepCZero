#include "function/shape_functions.hpp"
#include "container/tensor/tensor_all.hpp"

#include <algorithm>


Variable function::Concat::forward(const std::vector<Variable>& xs) {
	size_t n = xs.size();
	if (n == 0)
		throw std::runtime_error("Concat: empty input list");

	dcz::Device orig_device = xs[0].device();

	const auto& base_shape = xs[0].data().get_shape();
	size_t ndim = base_shape.size();
	int ax = axis;
	if (ax < 0) ax += static_cast<int>(ndim);

	split_sizes.clear();
	split_sizes.reserve(n);

	// Compute output shape
	std::vector<size_t> out_shape = base_shape;
	size_t total_axis_size = 0;
	for (size_t i = 0; i < n; i++) {
		if (!(xs[i].device() == orig_device))
			throw std::runtime_error("Concat: inputs must be on the same device");
		const auto& s = xs[i].data().get_shape();
		for (size_t d = 0; d < ndim; d++) {
			if (static_cast<int>(d) != ax && s[d] != base_shape[d])
				throw std::runtime_error("Concat: shape mismatch at dim " + std::to_string(d));
		}
		split_sizes.push_back(s[ax]);
		total_axis_size += s[ax];
	}
	out_shape[ax] = total_axis_size;

	std::vector<Tensor<>> tensors;
	tensors.reserve(n);
	for (const auto& x : xs) tensors.push_back(x.data());

#ifdef USE_SYCL
	if (orig_device.type == dcz::DeviceType::SYCL)
		return Variable(tensor::concat_sycl(tensors, static_cast<size_t>(ax)));
#endif
#ifdef USE_CUDA
	if (orig_device.type == dcz::DeviceType::CUDA)
		return Variable(tensor::concat_cuda(tensors, static_cast<size_t>(ax)));
#endif

	if (!orig_device.is_cpu())
		for (auto& t : tensors) t = t.cpu();

	// Compute total size and allocate
	size_t total_size = 1;
	for (auto s : out_shape) total_size *= s;
	std::vector<float> out_data(total_size);

	// Copy data: iterate over outer dims, concat along axis, iterate over inner dims
	size_t outer_size = 1;
	for (int d = 0; d < ax; d++) outer_size *= out_shape[d];
	size_t inner_size = 1;
	for (size_t d = ax + 1; d < ndim; d++) inner_size *= out_shape[d];

	size_t out_offset = 0;
	for (size_t o = 0; o < outer_size; o++) {
		for (size_t i = 0; i < n; i++) {
			const auto& t = tensors[i];
			size_t axis_len = split_sizes[i];
			size_t chunk = axis_len * inner_size;
			const float* src = t.raw_data().data() + o * chunk;
			std::copy(src, src + chunk, out_data.data() + out_offset);
			out_offset += chunk;
		}
	}

	Tensor<> result(out_shape, out_data);
	if (!orig_device.is_cpu()) result = result.to(orig_device);
	return Variable(result);
}

std::vector<Variable> function::Concat::backward(const Variable& gy) {
	size_t n = split_sizes.size();
	dcz::Device orig_device = gy.device();
	Tensor<> gy_cpu = !orig_device.is_cpu() ? gy.data().cpu() : gy.data();

	size_t ndim = gy_cpu.get_shape().size();
	int ax = axis;
	if (ax < 0) ax += static_cast<int>(ndim);

	std::vector<Variable> grads;
	grads.reserve(n);

	size_t start = 0;
	for (size_t i = 0; i < n; i++) {
		size_t end = start + split_sizes[i];
		Tensor<> gi = gy_cpu.slice(ax, start, end).contiguous();
		if (!orig_device.is_cpu()) gi = gi.to(orig_device);
		grads.push_back(Variable(gi));
		start = end;
	}

	return grads;
}


Variable function::Reshape::forward(const std::vector<Variable>& xs) {
	const Tensor<>& x_data = xs[0].data();
	x_shape = x_data.get_shape();

	// Ensure contiguous before reshape (transpose results may be non-contiguous)
	Tensor<> contiguous_data = x_data.is_contiguous() ? x_data : x_data.contiguous();
	Tensor<> result = contiguous_data.reshape(shape);
	return Variable(result);
}

std::vector<Variable> function::Reshape::backward(const Variable& gy) {
	return { reshape(gy, x_shape) };
}


Variable function::Transpose::forward(const std::vector<Variable>& xs) {
    const Tensor<>& x_data = xs[0].data();
    Tensor<> result = x_data.transpose(axes);
    return Variable(result);
}

std::vector<Variable> function::Transpose::backward(const Variable& gy) {
	if (axes.empty())
		return {transpose(gy)};

	size_t ndim = axes.size();
	std::vector<size_t> inv_axes(ndim);
	for (size_t i = 0; i < ndim; i++)
		inv_axes[axes[i]] = i;
    return { transpose(gy, inv_axes) };
}


static void bilinear_source(size_t dst, size_t in_size, size_t out_size, bool align_corners,
							size_t& i0, size_t& i1, float& lambda) {
	float src;
	if (align_corners) {
		float scale = out_size > 1 ? static_cast<float>(in_size - 1) / static_cast<float>(out_size - 1) : 0.0f;
		src = scale * static_cast<float>(dst);
	} else {
		float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
		src = std::max(scale * (static_cast<float>(dst) + 0.5f) - 0.5f, 0.0f);
	}
	i0 = static_cast<size_t>(src);
	i1 = i0 + (i0 < in_size - 1 ? 1 : 0);
	lambda = src - static_cast<float>(i0);
}

Variable function::Upsample::forward(const std::vector<Variable>& xs) {
	dcz::Device orig_device = xs[0].device();
	input_shape = xs[0].data().get_shape();

#ifdef USE_SYCL
	if (orig_device.type == dcz::DeviceType::SYCL)
		return Variable(bilinear
			? tensor::upsample_bilinear_sycl(xs[0].data(), scale_factor, scale_factor, align_corners)
			: tensor::upsample_nearest_sycl(xs[0].data(), scale_factor, scale_factor));
#endif
#ifdef USE_CUDA
	if (orig_device.type == dcz::DeviceType::CUDA)
		return Variable(bilinear
			? tensor::upsample_bilinear_cuda(xs[0].data(), scale_factor, scale_factor, align_corners)
			: tensor::upsample_nearest_cuda(xs[0].data(), scale_factor, scale_factor));
#endif

	const Tensor<> x = !orig_device.is_cpu() ? xs[0].data().cpu() : xs[0].data();

	// Input: [N, C, H, W]
	size_t N = input_shape[0];
	size_t C = input_shape[1];
	size_t H = input_shape[2];
	size_t W = input_shape[3];
	size_t sf = scale_factor;
	size_t OH = H * sf;
	size_t OW = W * sf;

	std::vector<size_t> out_shape = {N, C, OH, OW};
	size_t total = N * C * OH * OW;
	std::vector<float> out_data(total);

	if (bilinear) {
		const Tensor<> x_contig = x.contiguous();
		const float* x_ptr = x_contig.raw_data().data();

		#pragma omp parallel for collapse(2)
		for (size_t nc = 0; nc < N * C; nc++) {
			for (size_t oh = 0; oh < OH; oh++) {
				size_t h0, h1;
				float lh;
				bilinear_source(oh, H, OH, align_corners, h0, h1, lh);
				const float* plane = x_ptr + nc * H * W;
				for (size_t ow = 0; ow < OW; ow++) {
					size_t w0, w1;
					float lw;
					bilinear_source(ow, W, OW, align_corners, w0, w1, lw);
					out_data[(nc * OH + oh) * OW + ow] =
						(1.0f - lh) * ((1.0f - lw) * plane[h0 * W + w0] + lw * plane[h0 * W + w1])
						+ lh * ((1.0f - lw) * plane[h1 * W + w0] + lw * plane[h1 * W + w1]);
				}
			}
		}
	} else {
		const Tensor<> x_contig = x.contiguous();
		const float* x_ptr = x_contig.raw_data().data();

		#pragma omp parallel for collapse(2)
		for (size_t nc = 0; nc < N * C; nc++) {
			for (size_t oh = 0; oh < OH; oh++) {
				const float* in_row = x_ptr + nc * H * W + (oh / sf) * W;
				float* out_row = out_data.data() + (nc * OH + oh) * OW;
				for (size_t ow = 0; ow < OW; ow++)
					out_row[ow] = in_row[ow / sf];
			}
		}
	}

	Tensor<> result(out_shape, std::move(out_data));
	if (!orig_device.is_cpu()) result = result.to(orig_device);
	return Variable(result);
}

std::vector<Variable> function::Upsample::backward(const Variable& gy) {
	dcz::Device orig_device = gy.device();

	size_t N = input_shape[0];
	size_t C = input_shape[1];
	size_t H = input_shape[2];
	size_t W = input_shape[3];
	size_t sf = scale_factor;
	size_t OH = H * sf;
	size_t OW = W * sf;

#ifdef USE_SYCL
	if (orig_device.type == dcz::DeviceType::SYCL)
		return { Variable(bilinear
			? tensor::upsample_bilinear_backward_sycl(gy.data(), N, C, H, W, sf, sf, align_corners)
			: tensor::upsample_nearest_backward_sycl(gy.data(), N, C, H, W, sf, sf)) };
#endif
#ifdef USE_CUDA
	if (orig_device.type == dcz::DeviceType::CUDA)
		return { Variable(bilinear
			? tensor::upsample_bilinear_backward_cuda(gy.data(), N, C, H, W, sf, sf, align_corners)
			: tensor::upsample_nearest_backward_cuda(gy.data(), N, C, H, W, sf, sf)) };
#endif

	const Tensor<> gy_data = !orig_device.is_cpu() ? gy.data().cpu() : gy.data();

	Tensor<> gx(input_shape, 0.0f);

	if (bilinear) {
		const Tensor<> gy_contig = gy_data.contiguous();
		const float* gy_ptr = gy_contig.raw_data().data();
		float* gx_ptr = gx.raw_data().data();

		for (size_t nc = 0; nc < N * C; nc++) {
			float* plane = gx_ptr + nc * H * W;
			for (size_t oh = 0; oh < OH; oh++) {
				size_t h0, h1;
				float lh;
				bilinear_source(oh, H, OH, align_corners, h0, h1, lh);
				for (size_t ow = 0; ow < OW; ow++) {
					size_t w0, w1;
					float lw;
					bilinear_source(ow, W, OW, align_corners, w0, w1, lw);
					float g = gy_ptr[(nc * OH + oh) * OW + ow];
					plane[h0 * W + w0] += (1.0f - lh) * (1.0f - lw) * g;
					plane[h0 * W + w1] += (1.0f - lh) * lw * g;
					plane[h1 * W + w0] += lh * (1.0f - lw) * g;
					plane[h1 * W + w1] += lh * lw * g;
				}
			}
		}
	} else {
		// Nearest: every input pixel owns an sf x sf block of gy, so each
		// (plane, ih) row can be accumulated independently.
		const Tensor<> gy_contig = gy_data.contiguous();
		const float* gy_ptr = gy_contig.raw_data().data();
		float* gx_ptr = gx.raw_data().data();

		#pragma omp parallel for collapse(2)
		for (size_t nc = 0; nc < N * C; nc++) {
			for (size_t ih = 0; ih < H; ih++) {
				float* gx_row = gx_ptr + (nc * H + ih) * W;
				for (size_t dh = 0; dh < sf; dh++) {
					const float* gy_row = gy_ptr + (nc * OH + ih * sf + dh) * OW;
					for (size_t ow = 0; ow < OW; ow++)
						gx_row[ow / sf] += gy_row[ow];
				}
			}
		}
	}

	if (!orig_device.is_cpu()) {
		Tensor<> result = gx.to(orig_device);
		return { Variable(result) };
	}
	return { Variable(gx) };
}


// Gather: select rows by indices from [N, D] → [N_sel, D]
Variable function::Gather::forward(const std::vector<Variable>& xs) {
	dcz::Device orig_device = xs[0].device();
	const Tensor<> x = !orig_device.is_cpu() ? xs[0].data().cpu() : xs[0].data();
	const auto& shape = x.get_shape();
	src_rows = shape[0];

	size_t D = x.size() / src_rows;
	size_t N_sel = indices.size();
	const auto& x_data = x.raw_data();

	std::vector<float> out_data(N_sel * D);
	for (size_t i = 0; i < N_sel; i++) {
		const float* src = x_data.data() + indices[i] * D;
		std::copy(src, src + D, out_data.data() + i * D);
	}

	std::vector<size_t> out_shape = shape;
	out_shape[0] = N_sel;
	Tensor<> result(out_shape, out_data);
	if (!orig_device.is_cpu()) result = result.to(orig_device);
	return Variable(result);
}

std::vector<Variable> function::Gather::backward(const Variable& gy) {
	dcz::Device orig_device = gy.device();
	Tensor<> gy_cpu = !orig_device.is_cpu() ? gy.data().cpu() : gy.data();
	const auto& gy_data = gy_cpu.raw_data();
	size_t D = gy.size() / indices.size();

	Variable x_orig = inputs[0];
	std::vector<size_t> src_shape = x_orig.shape();
	Tensor<> gx(src_shape, 0.0f);

	for (size_t i = 0; i < indices.size(); i++) {
		for (size_t d = 0; d < D; d++) {
			gx({indices[i], d}) += gy_data[i * D + d];
		}
	}

	if (!orig_device.is_cpu()) gx = gx.to(orig_device);
	return { Variable(gx) };
}

