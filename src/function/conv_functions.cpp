#include "function/conv_functions.hpp"
#include "container/tensor/tensor_all.hpp"

// [Convolution]

Variable function::Conv2d::forward(const std::vector<Variable>& xs) {	
	// [N, C, H, W]
	const Tensor<> &x = xs[0].data();
	// [OC, C, KH, KW]
	const Tensor<> &W = xs[1].data();
	// [OC]
	const Tensor<> &b = xs[2].data();
	const auto w_shape = W.get_shape();
	size_t OC = w_shape[0];
	size_t KH = w_shape[2];
	size_t KW = w_shape[3];

	const bool pointwise = KH == 1 && KW == 1
		&& stride.first == 1 && stride.second == 1
		&& pad.first == 0 && pad.second == 0;

#ifdef USE_CUDNN
	if (!pointwise && x.device().type == dcz::DeviceType::CUDA) {
		Tensor<> y = tensor::conv2d_forward_cudnn(x, W, stride, pad);
		if (!b.empty())
			y += b.reshape({1, OC, 1, 1});
		return Variable(y);
	}
#endif

#ifdef USE_DNNL
	if (!pointwise && x.device().is_cpu())
		return Variable(tensor::conv2d_dnnl(x, W, b, stride, pad));
#endif

	// [N, C, KH, KW, OH, OW]
	const auto x_shape = x.get_shape();
	const Tensor<> col = pointwise
		? x.contiguous().reshape({x_shape[0], x_shape[1], 1, 1, x_shape[2], x_shape[3]})
		: im2col_array(x, {KH, KW}, stride, pad, false);
	const auto col_shape = col.get_shape();
	size_t N = col_shape[0];
	size_t CKK = col_shape[1] * KH * KW;
	size_t OH = col_shape[4];
	size_t OW = col_shape[5];

	// [N, OC, OH, OW]
	Tensor<> y = dot(W.reshape({OC, CKK}), col.reshape({N, CKK, OH * OW})).reshape({N, OC, OH, OW});

	if (!b.empty())
		y += b.reshape({1, OC, 1, 1});

	return Variable(y);
}

std::vector<Variable> function::Conv2d::backward(const Variable& gy) {
	// [N, C, H, W]
	Variable x(inputs[0]);
	// [OC, C, KH, KW]
	Variable W(inputs[1]);
	Variable b(inputs[2]);

	const auto &x_shape = x.shape(); 
	Variable gx = deconv2d(gy, W, stride, pad, {x_shape[2], x_shape[3]});

	Variable gW = conv2dgradw(x, gy, W, stride, pad);

	Variable gb;
	if (!b.empty())
		gb = sum(gy, {0,2,3});
	return {gx, gW, gb};
}

Variable function::Deconv2d::forward(const std::vector<Variable>& xs) {	
	// [N, OC_in, H_in, W_in]
	const Tensor<> &x = xs[0].data();
	// [OC, C, KH, KW]
	const Tensor<> &W = xs[1].data();
	const Tensor<> &b = xs[2].data();

	auto [SH, SW] = stride;
	auto [PH, PW] = pad;
	
	const auto x_shape = x.get_shape();
	const auto w_shape = W.get_shape();
	
	size_t OC = w_shape[0];
	size_t C = w_shape[1];
	size_t KH = w_shape[2];
	size_t KW = w_shape[3];

	size_t N = x_shape[0];
	size_t OC_in = x_shape[1];
	size_t H_in = x_shape[2];
	size_t W_in = x_shape[3];


	if (OC != OC_in)
		throw std::runtime_error("Deconv2d: W.shape[0] != x.shape[1]");

	size_t OH, OW;
	if (out_size == std::pair<size_t, size_t>{0,0}) {
		OH = get_deconv_outsize(H_in, KH, SH, PH);
		OW = get_deconv_outsize(W_in, KW, SW, PW);
	} else {
		OH = out_size.first;
		OW = out_size.second;
	}
	std::vector<size_t> output_shape = {N, C, OH, OW};

	// [OC, KH, KW, N, H, W]
	Tensor<> gcol = tensordot(W, x, {{0}, {1}});
	// [N, OC, KH, KW, H, W]
	gcol = gcol.transpose({3, 0, 1, 2, 4, 5}).contiguous();

	// [N, OC, OH, OW]
	Tensor<> y = col2im_array(gcol, output_shape, {KH, KW}, stride, pad, false);

	if (!b.empty()) {
		Tensor<> reshaped_b = b.reshape({1, b.size(), 1, 1});
		y += reshaped_b;
	}

	return Variable(y);
		
}

std::vector<Variable> function::Deconv2d::backward(const Variable& gy) {
	Variable x(inputs[0]);
	Variable W(inputs[1]);
	Variable b(inputs[2]);

	Variable gx = conv2d(gy, W, Tensor<>(), stride, pad);
	Variable gW = conv2dgradw(gy, x, W, stride, pad);
	Variable gb;
	if (!b.empty())
		gb = sum(gy, {0, 2, 3});
	return {gx, gW, gb};
}

Variable function::Conv2dGradW::forward(const std::vector<Variable>& xs) {	
	const Tensor<> &x = xs[0].data();
	const Tensor<> &gy = xs[1].data();

	Tensor<> col = im2col_array(x, kernel_size, stride, pad, false);
	
	Tensor<> gW = tensordot(gy, col, {{0,2,3}, {0,4,5}});

	return Variable(gW);
}

std::vector<Variable> function::Conv2dGradW::backward(const Variable& gW) {
	const Variable &x = inputs[0];
	const Variable &gy = inputs[1];
	const Variable b;

	size_t xh = x.shape()[2];
	size_t xw = x.shape()[3];
	Variable gx = deconv2d(gy, gW, b, stride, pad, {xh, xw});

	Variable ggy = conv2d(x, gW, b, stride, pad);
	return {gx, ggy};
}

// [Im2col]

Variable function::Im2col::forward(const std::vector<Variable>& xs) {
	const Tensor<>& x = xs[0].data();
	input_shape = x.get_shape();
	Tensor<> y = im2col_array(x, kernel_size, stride, pad, to_matrix);
	
	return Variable(y);
}

std::vector<Variable> function::Im2col::backward(const Variable& gy) {
	const Variable gx = col2im(gy, input_shape, kernel_size, stride, pad, to_matrix);
	return {gx};
}


Variable function::Col2im::forward(const std::vector<Variable>& xs) {
	const Tensor<>& x = xs[0].data();
	Tensor<> y = col2im_array(x, input_shape, kernel_size, stride, pad, to_matrix);
	
	return Variable(y);
}

std::vector<Variable> function::Col2im::backward(const Variable& gy) {
	const Variable gx = im2col(gy, kernel_size, stride, pad, to_matrix);
	return {gx};
}


