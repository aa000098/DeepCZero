// Cross-checks the strided reduction kernels (sum / max / argmax) and
// contiguous() against a slow per-index reference, on contiguous inputs and
// on transposed / sliced views where the raw buffer order differs from the
// logical order.
#include "deepczero.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace tensor;

static int failures = 0;

static Tensor<float> random_tensor(const std::vector<size_t>& shape, unsigned seed) {
	Tensor<float> t(shape);
	std::mt19937 gen(seed);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
	for (auto& v : t.raw_data()) v = dist(gen);
	return t;
}

static std::vector<size_t> unflatten(size_t flat, const std::vector<size_t>& shape) {
	std::vector<size_t> idx(shape.size());
	for (size_t i = shape.size(); i-- > 0;) {
		idx[i] = flat % shape[i];
		flat /= shape[i];
	}
	return idx;
}

static size_t numel(const std::vector<size_t>& shape) {
	size_t n = 1;
	for (size_t s : shape) n *= s;
	return n;
}

// Element-by-element copy through operator(): the reference for contiguous().
static Tensor<float> reference_contiguous(const Tensor<float>& x) {
	const auto shape = x.get_shape();
	Tensor<float> out(shape);
	for (size_t i = 0; i < numel(shape); ++i)
		out.raw_data()[i] = x(unflatten(i, shape));
	return out;
}

// Reference reductions index the source through operator(), so they are
// valid for views as well.
static Tensor<float> reference_sum(const Tensor<float>& x, const std::vector<int>& axes, bool keepdims) {
	const auto shape = x.get_shape();
	std::vector<bool> reduced(shape.size(), axes.empty());
	for (int a : axes) reduced[a < 0 ? a + shape.size() : a] = true;

	std::vector<size_t> out_shape;
	for (size_t d = 0; d < shape.size(); ++d) {
		if (!reduced[d]) out_shape.push_back(shape[d]);
		else if (keepdims) out_shape.push_back(1);
	}
	Tensor<float> out(out_shape, 0.0f);
	for (size_t i = 0; i < numel(shape); ++i) {
		auto idx = unflatten(i, shape);
		std::vector<size_t> oidx;
		for (size_t d = 0; d < shape.size(); ++d) {
			if (!reduced[d]) oidx.push_back(idx[d]);
			else if (keepdims) oidx.push_back(0);
		}
		// A full reduction without keepdims yields a 0-d tensor; index its
		// single element directly since operator() takes at least one index.
		if (oidx.empty()) out.raw_data()[0] += x(idx);
		else               out(oidx) += x(idx);
	}
	return out;
}

static void reference_max_argmax(const Tensor<float>& x, int axis, bool keepdims,
                                 Tensor<float>& max_out, Tensor<size_t>& arg_out) {
	const auto shape = x.get_shape();
	const size_t ax = axis < 0 ? axis + shape.size() : axis;
	std::vector<size_t> out_shape;
	for (size_t d = 0; d < shape.size(); ++d) {
		if (d != ax) out_shape.push_back(shape[d]);
		else if (keepdims) out_shape.push_back(1);
	}
	max_out = Tensor<float>(out_shape, -std::numeric_limits<float>::infinity());
	arg_out = Tensor<size_t>(out_shape, 0);
	for (size_t i = 0; i < numel(shape); ++i) {
		auto idx = unflatten(i, shape);
		std::vector<size_t> oidx;
		for (size_t d = 0; d < shape.size(); ++d) {
			if (d != ax) oidx.push_back(idx[d]);
			else if (keepdims) oidx.push_back(0);
		}
		const float v = x(idx);
		if (v > max_out(oidx)) {  // strict: first occurrence wins on ties
			max_out(oidx) = v;
			arg_out(oidx) = idx[ax];
		}
	}
}

static void expect_close(const std::string& name, const Tensor<float>& got, const Tensor<float>& ref,
                         float tol = 1e-5f) {
	if (got.get_shape() != ref.get_shape()) {
		std::cout << "[FAIL] " << name << ": shape mismatch" << std::endl;
		++failures;
		return;
	}
	if (!is_allclose(got, ref, tol, tol)) {
		const auto g = got.data();
		const auto r = ref.data();
		float max_abs = 0.0f, max_rel = 0.0f;
		for (size_t i = 0; i < g.size(); ++i) {
			const float d = std::fabs(g[i] - r[i]);
			max_abs = std::max(max_abs, d);
			max_rel = std::max(max_rel, d / (std::fabs(r[i]) + 1e-12f));
		}
		std::cout << "[FAIL] " << name << ": max abs diff " << max_abs
		          << ", max rel diff " << max_rel << std::endl;
		++failures;
		return;
	}
	std::cout << "[PASS] " << name << std::endl;
}

static void expect_equal(const std::string& name, const Tensor<size_t>& got, const Tensor<size_t>& ref) {
	if (got.get_shape() != ref.get_shape()) {
		std::cout << "[FAIL] " << name << ": shape mismatch" << std::endl;
		++failures;
		return;
	}
	const auto g = got.data();
	const auto r = ref.data();
	for (size_t i = 0; i < g.size(); ++i) {
		if (g[i] != r[i]) {
			std::cout << "[FAIL] " << name << " at " << i << ": " << g[i] << " vs " << r[i] << std::endl;
			++failures;
			return;
		}
	}
	std::cout << "[PASS] " << name << std::endl;
}

// `sum_tol` loosens the sum checks only: summation order differs from the
// reference, so long float reductions drift by a few ulps per element.
static void check_all(const std::string& tag, const Tensor<float>& x, float sum_tol = 1e-5f) {
	expect_close(tag + " contiguous", x.contiguous(), reference_contiguous(x));

	const int nd = static_cast<int>(x.get_shape().size());
	for (bool keep : {false, true}) {
		expect_close(tag + " sum all keep=" + std::to_string(keep), x.sum({}, keep), reference_sum(x, {}, keep), sum_tol);
		for (int a = 0; a < nd; ++a) {
			const std::string s = tag + " axis " + std::to_string(a) + " keep=" + std::to_string(keep);
			expect_close(s + " sum", x.sum({a}, keep), reference_sum(x, {a}, keep), sum_tol);

			Tensor<float> mref; Tensor<size_t> aref;
			reference_max_argmax(x, a, keep, mref, aref);
			expect_close(s + " max", x.max({a}, keep), mref);
			expect_equal(s + " argmax", x.argmax(a, keep), aref);
		}
	}
	if (nd >= 3)
		expect_close(tag + " sum {0,2}", x.sum({0, 2}, false), reference_sum(x, {0, 2}, false), sum_tol);
	if (nd == 4)
		expect_close(tag + " sum {0,2,3} keep", x.sum({0, 2, 3}, true), reference_sum(x, {0, 2, 3}, true), sum_tol);
}

int main() {
	// Contiguous inputs
	check_all("2d", random_tensor({5, 7}, 1));
	check_all("4d", random_tensor({2, 3, 4, 5}, 2));

	// Transposed view: raw buffer order != logical order
	Tensor<float> base = random_tensor({3, 4, 5}, 3);
	check_all("transposed", base.transpose({2, 0, 1}));

	// Slice view with a non-zero offset
	Tensor<float> big = random_tensor({6, 8}, 4);
	check_all("slice", big.slice(1, 2, 7));

	// Ties: argmax must return the first index
	Tensor<float> ties({2, 4}, 0.0f);
	ties.raw_data() = {1, 3, 3, 0,  5, 5, 5, 5};
	Tensor<size_t> expected_ties({2}, 0);
	expected_ties.raw_data() = {1, 0};
	expect_equal("argmax ties", ties.argmax(1, false), expected_ties);

	// Large tensor so the OpenMP branches are exercised
	check_all("large", random_tensor({8, 64, 32, 16}, 5), 1e-3f);

	if (failures) {
		std::cout << failures << " check(s) failed" << std::endl;
		return 1;
	}
	std::cout << "[OK] reduction_view_test passed." << std::endl;
	return 0;
}
