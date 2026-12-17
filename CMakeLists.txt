# @author Aleksander Dziągwa

cmake_minimum_required(VERSION 4.1)

project(Galaxy_sim C)
message("Build type: " ${CMAKE_BUILD_TYPE})

# Setup C compiler settings
set(CMAKE_C_STANDARD                23)
set(CMAKE_C_STANDARD_REQUIRED       ON)
set(CMAKE_C_EXTENSIONS              ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS   ON)

# Unified GPU backend selection: NONE, OPENMP, SYCL, CUDA (semicolon-separated for multiple)
set(GPU_BACKENDS "NONE" CACHE STRING "GPU backend(s) to compile: NONE, OPENMP, SYCL, CUDA")

set(GPU_SRCS        "")
set(GPU_DEFINITIONS "")
set(GPU_C_FLAGS     "")
set(GPU_CXX_FLAGS   "")
set(GPU_LINK_FLAGS  "")

set(USE_GPU_OPENMP OFF)
set(USE_GPU_SYCL   OFF)
set(USE_GPU_CUDA   OFF)

foreach(backend IN LISTS GPU_BACKENDS)
    string(TOUPPER "${backend}" backend_upper)
    if(backend_upper STREQUAL "" OR backend_upper STREQUAL "NONE")
        continue()
    elseif(backend_upper STREQUAL "OPENMP")
        set(USE_GPU_OPENMP ON)
    elseif(backend_upper STREQUAL "SYCL")
        set(USE_GPU_SYCL ON)
    elseif(backend_upper STREQUAL "CUDA")
        set(USE_GPU_CUDA ON)
    else()
        message(FATAL_ERROR "Unknown GPU backend '${backend}'. Valid values: NONE, OPENMP, SYCL, CUDA")
    endif()
endforeach()

if(USE_GPU_OPENMP)
    list(APPEND GPU_SRCS        src/OpenMP_GPU/gravity_vector_b.c)
    list(APPEND GPU_DEFINITIONS OPENMP_GPU)
    if(OMP_OFFLOAD_COMPILE_FLAGS)
        list(APPEND GPU_C_FLAGS    ${OMP_OFFLOAD_COMPILE_FLAGS})
        list(APPEND GPU_LINK_FLAGS ${OMP_OFFLOAD_LINK_FLAGS})
    else()
        list(APPEND GPU_C_FLAGS    -fiopenmp -fopenmp-targets=spir64)
        list(APPEND GPU_LINK_FLAGS -fiopenmp -fopenmp-targets=spir64)
    endif()
endif()

if(USE_GPU_SYCL)
    enable_language(CXX)
    set(CMAKE_CXX_STANDARD          20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    list(APPEND GPU_SRCS        src/SYCL_GPU/gravity_sycl.cpp)
    list(APPEND GPU_DEFINITIONS SYCL_GPU)
    if(SYCL_COMPILE_FLAGS)
        list(APPEND GPU_CXX_FLAGS  ${SYCL_COMPILE_FLAGS})
        list(APPEND GPU_LINK_FLAGS ${SYCL_LINK_FLAGS})
    else()
        list(APPEND GPU_CXX_FLAGS  -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device mtl-h")
        list(APPEND GPU_LINK_FLAGS -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device mtl-h")
    endif()
endif()

if(USE_GPU_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    list(APPEND GPU_SRCS        src/CUDA_GPU/gravity_cuda.cu)
    list(APPEND GPU_DEFINITIONS CUDA_GPU)
endif()

message(STATUS "Enabled GPU backends: ${GPU_BACKENDS}")

# Common C flags
set(COMMON_FLAGS -Wall -Wextra -Werror -pipe -march=native)

set(sources_SRCS
    src/main.c
    src/create_StarData.c
    src/basic_CPU/gravity_vector.c
    src/basic_CPU/multi_core_b.c
    src/basic_CPU/single_core_b.c
    src/naive_CPU/multi_core_n.c
    src/naive_CPU/single_core_n.c
    src/SIMD_CPU/multi_core_s.c
    src/SIMD_CPU/single_core_s.c
    ${GPU_SRCS}
)

add_executable(${CMAKE_PROJECT_NAME} ${sources_SRCS})

# Enable LTO only for pure CPU builds (host LTO conflicts with SYCL/CUDA/OMP device linking)
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error)
if(ipo_supported AND NOT GPU_SRCS)
    message(STATUS "IPO/LTO is supported. Enabling for Release build.")
    set_target_properties(${PROJECT_NAME} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
elseif(NOT ipo_supported)
    message(WARNING "IPO/LTO is not supported: ${ipo_error}")
endif()

target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
    ${GPU_DEFINITIONS}
)

target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${COMMON_FLAGS}>
    $<$<COMPILE_LANGUAGE:C>:${GPU_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -pipe -march=native ${GPU_CXX_FLAGS}>
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Debug>>:-O2 -ggdb3>
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG -fomit-frame-pointer>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
)

target_link_options(${CMAKE_PROJECT_NAME} PRIVATE
    ${GPU_LINK_FLAGS}
)

# Fetch PRNG lib
include(FetchContent)
FetchContent_Declare(
    nXoshiro256
    GIT_REPOSITORY https://github.com/plOloV2/nXoshiro256
    GIT_TAG        main
)
FetchContent_MakeAvailable(nXoshiro256)

find_package(OpenMP REQUIRED)

add_custom_target(
    GenerateVersionHeader
    COMMAND ${CMAKE_COMMAND}
        -D PROJ_ROOT=${CMAKE_CURRENT_SOURCE_DIR}
        -D TEMPLATE_FILE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_version/version.h.in
        -D OUTPUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/inc/version.h
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_version/git_version.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/inc/version.h
    COMMENT "Checking Git version..."
    VERBATIM
)
add_dependencies(${CMAKE_PROJECT_NAME} GenerateVersionHeader)

target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
    inc
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE nXoshiro256 OpenMP::OpenMP_C m)

set_target_properties(${PROJECT_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}
)
