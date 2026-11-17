// OpenMP runtime tuning applied when the library is loaded.
//
// Intel OpenMP (libiomp5, used by icpx builds) keeps worker threads spinning
// for KMP_BLOCKTIME (default 200 ms) after every parallel region. This
// framework interleaves many short OpenMP loops with MKL calls, so the
// spinning workers steal cores from the next region. Measured on YOLOv5s
// CPU inference: 2.2 s -> 1.06 s per image with blocktime 0.
//
// GNU OpenMP (libgomp) uses a short spin by default, so nothing is needed there.

#if defined(__INTEL_LLVM_COMPILER) && defined(_OPENMP)

#include <omp.h>
#include <cstdlib>

namespace {

struct OpenMPConfig {
	OpenMPConfig() {
		// Respect an explicit user setting.
		if (std::getenv("KMP_BLOCKTIME") == nullptr)
			kmp_set_blocktime(0);
	}
};

const OpenMPConfig openmp_config_instance;

} // namespace

#endif
