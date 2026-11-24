#pragma once

#ifdef USE_DNNL

#include <dnnl.hpp>
#include <map>
#include <mutex>
#include <tuple>
#include "container/tensor/tensor.hpp"
#include "container/tensor/tensor_functions.hpp"
#include "container/tensor/tensor_utils.hpp"

namespace tensor {

// Helper to check if we can use oneDNN for this operation
template<typename T>
constexpr bool can_use_dnnl() {
    return std::is_same<T, float>::value;  // oneDNN primarily optimized for float
}

namespace dnnl_detail {

inline dnnl::engine& cpu_engine() {
    static dnnl::engine eng(dnnl::engine::kind::cpu, 0);
    return eng;
}

inline dnnl::stream& cpu_stream() {
    static dnnl::stream s(cpu_engine());
    return s;
}

// Everything that depends only on the convolution shape. Creating a
// primitive involves kernel selection and JIT code generation, so it is
// cached per shape instead of being rebuilt on every call.
struct ConvPlan {
    dnnl::convolution_forward::primitive_desc pd;
    dnnl::convolution_forward prim;
    dnnl::memory::desc user_src_md, user_weights_md, user_dst_md;
    bool reorder_src = false, reorder_weights = false, reorder_dst = false;
    dnnl::reorder src_reorder, weights_reorder, dst_reorder;
    // Scratch buffers in the primitive's preferred (blocked) layout.
    dnnl::memory conv_src, conv_weights, conv_dst;
};

using ConvKey = std::tuple<int64_t, int64_t, int64_t, int64_t,   // N, C, H, W
                           int64_t, int64_t, int64_t,            // OC, KH, KW
                           int64_t, int64_t, int64_t, int64_t,   // SH, SW, PH, PW
                           bool>;                                // has bias

inline ConvPlan& conv_plan(const ConvKey& key) {
    using namespace dnnl;
    static std::map<ConvKey, ConvPlan> cache;
    static std::mutex mtx;

    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    auto [N, C, H, W, OC, KH, KW, SH, SW, PH, PW, has_bias] = key;
    const int64_t OH = (H + 2 * PH - KH) / SH + 1;
    const int64_t OW = (W + 2 * PW - KW) / SW + 1;

    auto& eng = cpu_engine();
    ConvPlan plan;

    plan.user_src_md     = memory::desc({N, C, H, W},    memory::data_type::f32, memory::format_tag::nchw);
    plan.user_weights_md = memory::desc({OC, C, KH, KW}, memory::data_type::f32, memory::format_tag::oihw);
    plan.user_dst_md     = memory::desc({N, OC, OH, OW}, memory::data_type::f32, memory::format_tag::nchw);

    // format_tag::any lets oneDNN pick the layout its fastest kernel wants.
    auto any_src_md     = memory::desc({N, C, H, W},    memory::data_type::f32, memory::format_tag::any);
    auto any_weights_md = memory::desc({OC, C, KH, KW}, memory::data_type::f32, memory::format_tag::any);
    auto any_dst_md     = memory::desc({N, OC, OH, OW}, memory::data_type::f32, memory::format_tag::any);
    auto bias_md        = memory::desc({OC}, memory::data_type::f32, memory::format_tag::x);

    memory::dims strides = {SH, SW};
    memory::dims pad_l = {PH, PW};
    memory::dims pad_r = {PH, PW};

    if (has_bias) {
        plan.pd = convolution_forward::primitive_desc(
            eng, prop_kind::forward_inference, algorithm::convolution_auto,
            any_src_md, any_weights_md, bias_md, any_dst_md, strides, pad_l, pad_r);
    } else {
        plan.pd = convolution_forward::primitive_desc(
            eng, prop_kind::forward_inference, algorithm::convolution_auto,
            any_src_md, any_weights_md, any_dst_md, strides, pad_l, pad_r);
    }
    plan.prim = convolution_forward(plan.pd);

    plan.reorder_src     = plan.pd.src_desc()     != plan.user_src_md;
    plan.reorder_weights = plan.pd.weights_desc() != plan.user_weights_md;
    plan.reorder_dst     = plan.pd.dst_desc()     != plan.user_dst_md;

    if (plan.reorder_src) {
        plan.conv_src = memory(plan.pd.src_desc(), eng);
        plan.src_reorder = reorder(memory(plan.user_src_md, eng, nullptr), plan.conv_src);
    }
    if (plan.reorder_weights) {
        plan.conv_weights = memory(plan.pd.weights_desc(), eng);
        plan.weights_reorder = reorder(memory(plan.user_weights_md, eng, nullptr), plan.conv_weights);
    }
    if (plan.reorder_dst) {
        plan.conv_dst = memory(plan.pd.dst_desc(), eng);
        plan.dst_reorder = reorder(plan.conv_dst, memory(plan.user_dst_md, eng, nullptr));
    }

    return cache.emplace(key, std::move(plan)).first->second;
}

} // namespace dnnl_detail

// oneDNN-optimized 2D convolution (forward pass)
// Input: x [N, C, H, W]
// Weight: w [OC, C, KH, KW]
// Bias: b [OC] (optional)
// Output: y [N, OC, OH, OW]
template<typename T>
Tensor<T> conv2d_dnnl(
    const Tensor<T>& x,
    const Tensor<T>& w,
    const Tensor<T>& b,
    std::pair<size_t, size_t> stride = {1, 1},
    std::pair<size_t, size_t> padding = {0, 0}
) {
    static_assert(can_use_dnnl<T>(), "oneDNN conv2d only supports float type");
    using namespace dnnl;

    auto x_shape = x.get_shape();  // [N, C, H, W]
    auto w_shape = w.get_shape();  // [OC, C, KH, KW]
    if (x_shape.size() != 4 || w_shape.size() != 4)
        throw std::runtime_error("conv2d_dnnl: input must be 4D tensors");

    const size_t N = x_shape[0], C = x_shape[1], H = x_shape[2], W = x_shape[3];
    const size_t OC = w_shape[0], KH = w_shape[2], KW = w_shape[3];
    const size_t SH = stride.first, SW = stride.second;
    const size_t PH = padding.first, PW = padding.second;
    const size_t OH = (H + 2 * PH - KH) / SH + 1;
    const size_t OW = (W + 2 * PW - KW) / SW + 1;
    const bool has_bias = !b.empty();

    auto& eng = dnnl_detail::cpu_engine();
    auto& s = dnnl_detail::cpu_stream();
    auto& plan = dnnl_detail::conv_plan({
        (int64_t)N, (int64_t)C, (int64_t)H, (int64_t)W,
        (int64_t)OC, (int64_t)KH, (int64_t)KW,
        (int64_t)SH, (int64_t)SW, (int64_t)PH, (int64_t)PW, has_bias});

    // Wrap tensor buffers directly; no copies.
    Tensor<T> x_c = x.contiguous();
    Tensor<T> w_c = w.contiguous();
    Tensor<T> y({N, OC, OH, OW});

    memory user_src(plan.user_src_md, eng, const_cast<T*>(x_c.raw_data().data()));
    memory user_weights(plan.user_weights_md, eng, const_cast<T*>(w_c.raw_data().data()));
    memory user_dst(plan.user_dst_md, eng, y.raw_data().data());

    memory src = user_src;
    if (plan.reorder_src) {
        plan.src_reorder.execute(s, user_src, plan.conv_src);
        src = plan.conv_src;
    }
    memory weights = user_weights;
    if (plan.reorder_weights) {
        plan.weights_reorder.execute(s, user_weights, plan.conv_weights);
        weights = plan.conv_weights;
    }
    memory dst = plan.reorder_dst ? plan.conv_dst : user_dst;

    std::unordered_map<int, memory> args = {
        {DNNL_ARG_SRC, src},
        {DNNL_ARG_WEIGHTS, weights},
        {DNNL_ARG_DST, dst},
    };
    Tensor<T> b_c;
    if (has_bias) {
        b_c = b.contiguous();
        args.emplace(DNNL_ARG_BIAS,
                     memory(plan.pd.bias_desc(), eng, const_cast<T*>(b_c.raw_data().data())));
    }
    plan.prim.execute(s, args);

    if (plan.reorder_dst)
        plan.dst_reorder.execute(s, plan.conv_dst, user_dst);

    s.wait();
    return y;
}

} // namespace tensor

#endif // USE_DNNL
