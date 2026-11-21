#pragma once

#include "container/tensor/tensorbase.hpp"
#include "container/tensor/tensor1D.hpp"
#include "container/tensor/tensorND.hpp"
#include "config/device.hpp"

#include <memory>

namespace tensor {
	template<typename T = float>
	class Tensor {
	private:
		std::shared_ptr<TensorBase<T>> impl;

		// Device support: CPU tensors use impl, device tensors use device_buf_
		dcz::Device device_;
		std::shared_ptr<dcz::DeviceBuffer<T>> device_buf_;
		std::vector<size_t> device_shape_;
		std::vector<size_t> device_strides_;

	public:
		Tensor() : impl(std::make_shared<TensorND<T>>()) {};

		explicit Tensor(std::shared_ptr<TensorBase<T>> ptr) 
			: impl(std::move(ptr)) {};

		Tensor(size_t len, T init = T())
			: impl(std::make_shared<Tensor1D<T>>(len, init)) {};

		Tensor(	const std::vector<size_t>& shape, 
				T init = T{}) {
			if (shape.size() == 0)
				impl = std::make_shared<Tensor1D<T>>(std::vector<T>{init});
			else if(shape.size() == 1)
				impl = std::make_shared<Tensor1D<T>>(shape[0], init);
			else
				impl = std::make_shared<TensorND<T>>(shape, init);
		};
		
		Tensor(	const std::initializer_list<size_t>& shape, 
				T init = T{}) {
			*this = Tensor(std::vector<size_t>(shape), init);
		};

		Tensor(	const std::vector<size_t>& shape,
				std::vector<T> init) {
			if (shape.size() == 0)
				impl = std::make_shared<Tensor1D<T>>(std::vector<T>{init});
			else if (shape.size() == 1)
				impl = std::make_shared<Tensor1D<T>>(std::move(init));
			else
				impl = std::make_shared<TensorND<T>>(shape, std::move(init));
		};

// arithmetic operators
		Tensor<T>& operator+=(const Tensor<T>& other) {
			add_inplace(*this, other);
			return *this;
		}

		Tensor<T>& operator-=(const Tensor<T>& other) {
			sub_inplace(*this, other);
			return *this;
		}

		Tensor<T>& operator*=(const Tensor<T>& other) {
			mul_inplace(*this, other);
			return *this;
		}

		Tensor<T>& operator/=(const Tensor<T>& other) {
			div_inplace(*this, other);
			return *this;
		}

		Tensor<T> operator+=(T scalar) {
			add_scalar_inplace(*this, scalar);
			return *this;
		}

		Tensor<T> operator-=(T scalar) {
			sub_scalar_inplace(*this, scalar);
			return *this;
		}

		Tensor<T>& operator*=(T scalar) {
			mul_scalar_inplace(*this, scalar);
			return *this;
		}

		Tensor<T>& operator/=(T scalar) {
			div_scalar_inplace(*this, scalar);
			return *this;
		}

// slicing operators
		Tensor<T> operator[](size_t idx) const {
			return Tensor<T>((*impl)[idx]); };
		
		T& operator()(const std::vector<size_t>& indices) {
			return (*impl)(indices); };

		const T& operator()(const std::vector<size_t>& indices) const {
			return (*impl)(indices); };
	
		Tensor<T> slice(size_t dim, size_t start, size_t end) const {
			std::shared_ptr<TensorBase<T>> sliced_tensor = impl->slice(dim, start, end);
			return Tensor<T>(sliced_tensor);
		};

		Tensor<T> slice(const std::vector<std::pair<size_t, size_t>>& ranges) const {
			if (ranges.size() > this->ndim())
				throw std::runtime_error("Too many slicing dimensions");

			Tensor<T> result = *this;
			for (size_t dim = 0; dim < ranges.size(); ++dim) {
				auto [start, end] = ranges[dim];
				result = result.slice(dim, start, end);
			}
			return result;
		}

		Tensor<T> gather_rows(const std::vector<size_t>& indices) const;
		Tensor<T> gather_rows(const Tensor<size_t>& indices) const {
			return this->gather_rows(indices.raw_data()); };

		Tensor<T>& operator=(const TensorView<T>& view) {
			this->impl = std::make_shared<TensorView<T>>(view);
			return *this;
		}

// common functions
		TensorView<T> view() const;
		std::vector<size_t> get_shape() const {
			if (is_device()) return device_shape_;
			return impl->get_shape(); };
		std::vector<size_t> shape() const { return get_shape(); };
		std::vector<size_t> get_strides() const {
			if (is_device()) return device_strides_;
			return impl->get_strides(); };
		size_t get_offset() const {
			if (is_device()) return 0;
			return impl->get_offset(); };
		size_t size() const {
			if (is_device()) return device_buf_ ? device_buf_->size() : 0;
			return impl->size(); };
		size_t numel() const { return size(); };
		size_t nbytes() const { return size() * sizeof(T); };
		size_t ndim() const {
			return get_shape().size(); };
		size_t dim() const { return ndim(); };
		bool empty() const {
			if (is_device()) return !device_buf_ || device_buf_->size() == 0;
			if (!impl) return true;
			else return impl->empty(); };
		std::vector<T> data() const;

		std::shared_ptr<std::vector<T>> shared_data() const {
			if (is_device()) throw std::runtime_error("Cannot access shared_data() on device tensor");
			return impl->shared_data(); };
		std::vector<T>& raw_data() {
			if (is_device()) throw std::runtime_error("Cannot access raw_data() on device tensor. Use .cpu() first");
			return impl->raw_data(); };
		const std::vector<T>& raw_data() const {
			if (is_device()) throw std::runtime_error("Cannot access raw_data() on device tensor. Use .cpu() first");
			return impl->raw_data(); };

		std::vector<T> view_data() const;

// Tensor functions
		Tensor<T> clone() const {
			// Deep copy: always create new tensor with copied data
			if (is_device())
				return from_device(device_, device_buf_->clone(), device_shape_, device_strides_);
			auto shape = get_shape();
			if (is_contiguous()) {
				return Tensor<T>(shape, std::vector<T>(raw_data()));
			}
			return this->contiguous();
		}
		Tensor<T> reshape_like(const Tensor<T>& other) const;
		Tensor<T> reshape(const std::vector<size_t>& new_shape) const;
		Tensor<T> transpose(const std::vector<size_t>& axes={}) const;
		Tensor<T> sum(const std::vector<int>& axis = {},
						 bool keepdims = false) const;
		Tensor<T> max(const std::vector<int>& axes,
						bool keepdims = false) const;
		Tensor<size_t> argmax(int axis, 
								bool keepdims = false) const;
		Tensor<uint8_t> equal(const Tensor<T>& other) const; 
		float mean() const;
	
		Tensor<T> pad(const std::vector<std::pair<size_t, size_t>>& padding, T pad_value) const;

		bool is_contiguous() const;
		Tensor<T> contiguous() const;
		Tensor<T> ravel() const;
		Tensor<T> flatten() const;

// gemm functions
		Tensor<T>& dot(const Tensor<T>& other) {
			return dot(*this, other);
		}
		
		Tensor<T>& tensordot(const Tensor<T>& other, const std::pair<std::vector<int>, std::vector<int>> axes) {
			return tensordot(*this, other, axes);
		}

// io functions
		void to_csv(const std::string& filename, 
					bool index = false, 
					bool header = false, 
					char delimiter = ',');

		static Tensor<T> from_csv(	const std::string& filename, 
							bool index = false,
							bool header = false,
							char delimiter = ',');

		void show() const {
			if (!impl) std::cout << "[  ]" << std::endl;
			else impl->show(); };

// device functions
		dcz::Device device() const { return device_; }
		bool is_cpu() const { return device_.is_cpu(); }
		bool is_device() const { return !device_.is_cpu(); }

		Tensor<T> to(const dcz::Device& target) const;
		Tensor<T> cpu() const { return to(dcz::cpu()); }

		// Access device buffer (for GPU kernel dispatch)
		std::shared_ptr<dcz::DeviceBuffer<T>> device_buffer() const { return device_buf_; }

		// Static factories
		static Tensor<T> zeros(const std::vector<size_t>& shape) {
			return Tensor<T>(shape, T(0));
		}

		static Tensor<T> ones(const std::vector<size_t>& shape) {
			return Tensor<T>(shape, T(1));
		}

		static Tensor<T> full(const std::vector<size_t>& shape, T value) {
			return Tensor<T>(shape, value);
		}

		static Tensor<T> zeros_like(const Tensor<T>& other) {
			return Tensor<T>(other.get_shape(), T(0));
		}

		static Tensor<T> ones_like(const Tensor<T>& other) {
			return Tensor<T>(other.get_shape(), T(1));
		}

		static Tensor<T> full_like(const Tensor<T>& other, T value) {
			return Tensor<T>(other.get_shape(), value);
		}

		// Static factory for device tensors
		static Tensor<T> from_device(const dcz::Device& dev,
									 std::shared_ptr<dcz::DeviceBuffer<T>> buf,
									 const std::vector<size_t>& shape,
									 const std::vector<size_t>& strides) {
			Tensor<T> t;
			t.impl = nullptr;
			t.device_ = dev;
			t.device_buf_ = std::move(buf);
			t.device_shape_ = shape;
			t.device_strides_ = strides;
			return t;
		}
	};
}

#include "container/tensor/tensor.tpp"
