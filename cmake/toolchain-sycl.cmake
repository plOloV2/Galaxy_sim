set(CMAKE_C_COMPILER   icx)
set(CMAKE_CXX_COMPILER icpx)

set(SYCL_GPU_SRCS
    src/SYCL_GPU/gravity_sycl.cpp
)

set(SYCL_GPU_DEFINITIONS
    SYCL_GPU
)

# AOT compilation specifically for Intel Core Ultra 7 155H (Meteor Lake-H / Xe-LPG).
# If ocloc is not installed, remove the -fsycl-targets and -Xsycl-target-backend flags to use JIT.
set(SYCL_COMPILE_FLAGS
    -fsycl
    -fsycl-targets=spir64_gen
    -Xsycl-target-backend=spir64_gen "-device mtl-h"
)

set(SYCL_LINK_FLAGS
    -fsycl
    -fsycl-targets=spir64_gen
    -Xsycl-target-backend=spir64_gen "-device mtl-h"
)
