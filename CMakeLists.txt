cmake_minimum_required(VERSION 3.31)

# LocalMind is built as C++23 named modules; no compiler extensions, so that a BMI is the same for every unit.
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(LocalMind VERSION 0.7.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Cppmcache)
include(Dependencies)
include(Shaders)
include(Hip)
include(Cuda)
include(Metal)
include(D3D12)

option(LOCALMIND_NATIVE "Tune the CPU kernels for the build machine (-march=native, /arch:AVX2 with MSVC)" ON)
option(LOCALMIND_VULKAN "Build the Vulkan compute backend and the GPU probes" ON)
option(LOCALMIND_HIP "Build the HIP compute backend for AMD GPUs (Linux; needs the HIP headers, not the runtime)" OFF)
option(LOCALMIND_CUDA "Build the CUDA compute backend for NVIDIA GPUs (Linux and Windows; needs the CUDA toolkit to build, not to run)" OFF)
if(APPLE)
    option(LOCALMIND_METAL "Build the Metal compute backend for Apple GPUs (macOS)" ON)
endif()
if(WIN32)
    option(LOCALMIND_D3D12 "Build the Direct3D 12 backend for the adapters of Windows" ON)
endif()
option(LOCALMIND_BUILD_TESTS "Build the unit tests" ON)

find_package(Threads REQUIRED)
if(LOCALMIND_VULKAN)
    find_package(Vulkan)
    if(NOT Vulkan_FOUND)
        message(STATUS "LocalMind: Vulkan SDK not found, the GPU backend is disabled")
        set(LOCALMIND_VULKAN OFF)
    endif()
endif()
if(LOCALMIND_HIP)
    localmind_find_hip(hip_include)
    if(NOT hip_include)
        set(LOCALMIND_HIP OFF)
    endif()
endif()
if(LOCALMIND_CUDA)
    localmind_find_cuda(cuda_include)
    if(NOT cuda_include)
        set(LOCALMIND_CUDA OFF)
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Core: every subsystem is a named module. Third-party and standard headers only appear in global module fragments.
# ---------------------------------------------------------------------------------------------------------------------
add_library(localmind_core STATIC)
# Results of a benchmark only compare between builds of the same type and flags (lm.records).
# Each configuration has its own flags, and a multi-config generator only knows at build time which one it builds.
set(build_flags "${CMAKE_CXX_FLAGS} native=${LOCALMIND_NATIVE} vulkan=${LOCALMIND_VULKAN} hip=${LOCALMIND_HIP} cuda=${LOCALMIND_CUDA} metal=${LOCALMIND_METAL}")
foreach(config IN ITEMS Release Debug RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" upper)
    string(APPEND build_flags " $<$<CONFIG:${config}>:${CMAKE_CXX_FLAGS_${upper}}>")
endforeach()
string(REGEX REPLACE "[\"\\\\]" "" build_flags "${build_flags}")
set_property(SOURCE src/core/BenchmarkRecords.cppm APPEND PROPERTY COMPILE_DEFINITIONS "LOCALMIND_BUILD_FLAGS=\"$<CONFIG> ${build_flags}\"")
target_sources(localmind_core
    PUBLIC FILE_SET CXX_MODULES BASE_DIRS src/core FILES
        src/core/Json.cppm
        src/core/Settings.cppm
        src/core/Trials.cppm
        src/core/Util.cppm
        src/core/Timeline.cppm
        src/core/StepTimes.cppm
        src/core/ExpertCache.cppm
        src/core/Routes.cppm
        src/core/Insight.cppm
        src/core/Paired.cppm
        src/core/Layout.cppm
        src/core/Scratch.cppm
        src/core/Segment.cppm
        src/core/Execution.cppm
        src/core/Session.cppm
        src/core/DirectIo.cppm
        src/core/Reads.cppm
        src/core/ReadsUring.cppm
        src/core/ReadsSystem.cppm
        src/core/ExpertStore.cppm
        src/core/Gguf.cppm
        src/core/Hardware.cppm
        src/core/Hip.cppm
        src/core/Cuda.cppm
        src/core/D3D12.cppm
        src/core/Hub.cppm
        src/core/Image.cppm
        src/core/Vision.cppm
        src/core/Model.cppm
        src/core/Profile.cppm
        src/core/Planner.cppm
        src/core/Tokenizer.cppm
        src/core/Kernels.cppm
        src/core/Streams.cppm
        src/core/Metal.cppm
        src/core/Compute.cppm
        src/core/Engine.cppm
        src/core/OpenAi.cppm
        src/core/Trace.cppm
        src/core/Benchmark.cppm
        src/core/BenchmarkRecords.cppm
        src/core/Quality.cppm
        src/core/Optimise.cppm
        src/core/Score.cppm
        src/core/Suggest.cppm
        src/core/ReadBench.cppm
        src/core/ReadCaps.cppm
        src/core/ReadSchedule.cppm
        src/core/Tools.cppm
    PRIVATE
        src/core/HardwareProbe.cpp
        src/core/Devices.cpp
        src/core/Links.cpp
        src/core/KernelsW4A8.cpp
        src/core/KernelsAttention.cpp
        src/core/KernelsGguf.cpp
        src/core/HardwareBench.cpp
        src/core/Gpu.cpp
        src/core/UploadRoutes.cpp
        src/core/HipRuntime.cpp
        src/core/HipContext.cpp
        src/core/CudaRuntime.cpp
        src/core/CudaContext.cpp
        src/core/CudaCopies.cpp
        src/core/D3D12Runtime.cpp
        src/core/D3D12Context.cpp
        src/core/MetalContext.cpp
        src/core/HubClient.cpp
        src/core/ImagePng.cpp
        src/core/ImageJpeg.cpp
        src/core/ImagePrepare.cpp
        src/core/ModelFiles.cpp
        src/core/PlannerImpl.cpp
        src/core/EngineNemoChonk.cpp
        src/core/EngineDense.cpp
        src/core/EngineMock.cpp
        src/core/Insight.cpp
        src/core/Sampling.cpp
        src/core/ComputeProgram.cpp
        src/core/ComputeVulkan.cpp
        src/core/ComputeStreams.cpp)
target_compile_features(localmind_core PUBLIC cxx_std_23)
target_link_libraries(localmind_core PUBLIC Threads::Threads)
if(LOCALMIND_VULKAN)
    target_link_libraries(localmind_core PRIVATE Vulkan::Vulkan)
    target_compile_definitions(localmind_core PRIVATE LOCALMIND_VULKAN=1)
    localmind_add_shaders(localmind_core src/core/shaders/matvec_bf16.comp src/core/shaders/matvec_fp8.comp src/core/shaders/matvec_int6.comp src/core/shaders/matmat_bf16.comp src/core/shaders/matmat_fp8.comp src/core/shaders/weave_tokens.comp src/core/shaders/matvec_q8_0.comp src/core/shaders/matvec_q6_k.comp src/core/shaders/matvec_q4_k.comp src/core/shaders/matvec_mxfp4.comp src/core/shaders/fake_quant_fp8.comp
        src/core/shaders/matvec_w4a8.comp src/core/shaders/quantize_int8.comp src/core/shaders/round_bf16.comp src/core/shaders/gdp_convolve.comp src/core/shaders/gdp_recur.comp src/core/shaders/gdp_recur_wide.comp
        src/core/shaders/gdp_gate.comp src/core/shaders/mix_streams.comp src/core/shaders/write_streams.comp
        src/core/shaders/rms_norm.comp src/core/shaders/rms_norm_exact.comp src/core/shaders/clamped_relu2.comp src/core/shaders/add.comp
        src/core/shaders/fp8_rows.comp src/core/shaders/layer_norm.comp src/core/shaders/indexer_scores.comp src/core/shaders/indexer_scores_shared.comp src/core/shaders/top_k.comp src/core/shaders/shortlist.comp
        src/core/shaders/sparse_attend.comp src/core/shaders/fake_quant_blocks.comp
        src/core/shaders/route.comp src/core/shaders/routed_expert.comp src/core/shaders/grouped_expert.comp src/core/shaders/mix_experts.comp src/core/shaders/expert_args.comp
        src/core/shaders/encoder_matmul.comp src/core/shaders/encoder_attend.comp)
    localmind_add_matrix_shaders(localmind_core src/core/shaders/pack_tokens.comp src/core/shaders/coopmat_bf16.comp src/core/shaders/coopmat_fp8.comp src/core/shaders/coopmat_int8.comp src/core/shaders/coopmat_int6.comp src/core/shaders/grouped_coopmat.comp src/core/shaders/grouped_coopmat.comp@FOURS)
endif()
if(LOCALMIND_HIP)
    # The units that see the SDK, and they alone.
    set_source_files_properties(src/core/HipRuntime.cpp src/core/HipContext.cpp PROPERTIES COMPILE_DEFINITIONS "LOCALMIND_HIP=1;__HIP_PLATFORM_AMD__=1")
    target_include_directories(localmind_core SYSTEM PRIVATE "${hip_include}")
    target_link_libraries(localmind_core PRIVATE ${CMAKE_DL_LIBS})
    localmind_add_hip_kernels(localmind_core src/core/hip/platform.hip src/core/hip/common.hip src/core/hip/products.hip src/core/hip/encoder.hip src/core/hip/experts.hip src/core/hip/steps.hip src/core/hip/shared.hip src/core/hip/grouped.hip)
endif()
if(LOCALMIND_CUDA)
    # The units that see the SDK, and they alone.
    set(cuda_rows 1)   # of a matrix, that one workgroup computes (docs/inference/cuda.md)
    set_source_files_properties(src/core/CudaRuntime.cpp src/core/CudaContext.cpp src/core/CudaCopies.cpp PROPERTIES COMPILE_DEFINITIONS "LOCALMIND_CUDA=1;LOCALMIND_CUDA_ROWS=${cuda_rows}")
    target_include_directories(localmind_core SYSTEM PRIVATE "${cuda_include}")
    target_link_libraries(localmind_core PRIVATE ${CMAKE_DL_LIBS})
    # All but the platform is shared with HIP.
    localmind_add_cuda_kernels(localmind_core ${cuda_rows} src/core/cuda/platform.cu src/core/hip/common.hip src/core/hip/products.hip src/core/hip/encoder.hip src/core/hip/experts.hip src/core/hip/steps.hip src/core/hip/grouped.hip src/core/cuda/tiles.cu)
endif()
if(LOCALMIND_D3D12)
    # The units that see the Windows SDK. Its libraries are opened at run time: nothing is linked (docs/adr/0098).
    set_source_files_properties(src/core/D3D12Runtime.cpp PROPERTIES COMPILE_DEFINITIONS "LOCALMIND_D3D12=1")
    localmind_find_dxc(dxc)
    if(dxc)
        # Of a matrix, the rows that one workgroup computes; then the rows and the vectors of its tiles.
        set(d3d12_shapes ROWS=1 TILE_ROWS=8 TILE_VECTORS=8)
        set_source_files_properties(src/core/D3D12Context.cpp PROPERTIES COMPILE_DEFINITIONS "LOCALMIND_D3D12_KERNELS=1;${d3d12_shapes}")
        localmind_add_d3d12_kernels(localmind_core "${d3d12_shapes}"
            src/core/d3d12/transfers.hlsl copyWords zeroWords
            src/core/d3d12/products.hlsl matvecBf16 matvecFp8 matmatBf16 matmatFp8 matvecQ8 matvecQ6 matvecQ4 roundValues
            src/core/d3d12/steps.hlsl clampedRelu2 addTo mixStreams writeStreams rmsNormSums rmsNorm layerNormSums layerNorm gdpConvolve gdpRecur gdpGate
                fakeQuantFp8 fp8Rows indexerScores topKCount topKPick topKClear topKBlocks topKOffsets topKWrite sparseScores sparseWeights sparseSums routeExperts mixExperts
            src/core/d3d12/experts.hlsl expertProduct expertProductInt8 quantizeInt8
            src/core/d3d12/encoder.hlsl encoderAttend)
    endif()
endif()
if(LOCALMIND_METAL)
    set_source_files_properties(src/core/MetalContext.cpp PROPERTIES COMPILE_DEFINITIONS "LOCALMIND_METAL=1")
    target_link_libraries(localmind_core PRIVATE "-framework Metal" "-framework Foundation" objc)
    localmind_add_metal_kernels(localmind_core src/core/metal/common.metal src/core/metal/products.metal src/core/metal/encoder.metal src/core/metal/experts.metal src/core/metal/steps.metal)
endif()
if(MSVC)
    # Every unit that imports the modules must be compiled with the same /utf-8 as they were, or MSVC warns (C5050).
    target_compile_options(localmind_core PRIVATE /W4 PUBLIC /utf-8)
    target_compile_definitions(localmind_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    # MSVC has no -march=native: ask the build machine whether it has AVX2 and FMA, which every unit importing the modules
    # must then be compiled for too.
    if(LOCALMIND_NATIVE AND NOT CMAKE_CROSSCOMPILING AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
        include(CheckCXXSourceRuns)
        check_cxx_source_runs("
            #include <intrin.h>
            int main() {
                int r[4];
                __cpuid(r, 1);
                const bool fma = (r[2] & (1 << 12)) != 0, saved = (r[2] & (1 << 27)) != 0;
                __cpuidex(r, 7, 0);
                return fma && saved && (r[1] & (1 << 5)) != 0 && (_xgetbv(0) & 6) == 6 ? 0 : 1;
            }" LOCALMIND_HOST_AVX2)
        if(LOCALMIND_HOST_AVX2)
            target_compile_options(localmind_core PUBLIC /arch:AVX2)
        endif()
    endif()
else()
    target_compile_options(localmind_core PRIVATE -Wall -Wextra -Wpedantic)
    set_source_files_properties(src/core/KernelsAttention.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # its order of roundings is the same everywhere (docs/adr/0071)
    if(LOCALMIND_NATIVE)
        target_compile_options(localmind_core PRIVATE -march=native)
    endif()
endif()
if(WIN32)
    target_link_libraries(localmind_core PRIVATE cfgmgr32 ntdll)   # the device tree for the PCIe links, the load of each processor
endif()
if(APPLE)
    target_link_libraries(localmind_core PRIVATE "-framework IOKit" "-framework CoreFoundation")
endif()
localmind_enable_cache(localmind_core)

# ---------------------------------------------------------------------------------------------------------------------
# Facade: the only unit that imports the modules and is called by ordinary (header based) code.
# ---------------------------------------------------------------------------------------------------------------------
add_library(localmind_api STATIC src/app/Api.cpp)
target_include_directories(localmind_api PUBLIC src/app)
target_link_libraries(localmind_api PRIVATE localmind_core)
target_compile_definitions(localmind_api PRIVATE LOCALMIND_VERSION_TEXT="${PROJECT_VERSION}")
localmind_enable_cache(localmind_api)

# ---------------------------------------------------------------------------------------------------------------------
# Application: WebFront interface (native window, or headless with the interface in a web browser).
# WebFront is header-only and must not be module-scanned with GCC 16, so this target only sees Api.hpp.
# ---------------------------------------------------------------------------------------------------------------------
add_executable(localmind src/app/Main.cpp)
target_link_libraries(localmind PRIVATE localmind_api WebFront::WebFront)
target_compile_definitions(localmind PRIVATE LOCALMIND_VERSION_TEXT="${PROJECT_VERSION}")
webfront_use_native_window(localmind)
webfront_embed_directory(localmind ui CLASS AppUI NAMESPACE lmui EXCLUDE "(^|/)[.]")
webfront_disable_module_scan(localmind)
localmind_enable_cache(localmind)
if(WIN32)
    target_sources(localmind PRIVATE src/app/utf8.manifest)   # char is UTF-8 in the whole process (ADR 0021)
endif()

if(LOCALMIND_BUILD_TESTS)
    enable_testing()
    # The tests are scenarios of the behaviour-driven framework of WebFront (webfront::bdd): CTest gets one case per scenario.
    add_executable(localmind_tests
        tests/Main.cpp
        tests/CoreTests.cpp
        tests/DeviceTests.cpp
        tests/HipTests.cpp
        tests/CudaTests.cpp
        tests/D3D12Tests.cpp
        tests/MetalTests.cpp
        tests/LayoutTests.cpp
        tests/ScratchTests.cpp
        tests/SegmentTests.cpp
        tests/ExecutionTests.cpp
        tests/SessionTests.cpp
        tests/FootprintTests.cpp
        tests/SettingsTests.cpp
        tests/BenchmarkTests.cpp
        tests/QualityTests.cpp
        tests/OptimiseTests.cpp
        tests/ScoreTests.cpp
        tests/SuggestTests.cpp
        tests/TokenizerTests.cpp
        tests/ImageTests.cpp
        tests/VisionTests.cpp
        tests/KernelTests.cpp
        tests/OpenAiTests.cpp
        tests/TraceTests.cpp
        tests/TimelineTests.cpp
        tests/RoutesTests.cpp
        tests/InsightTests.cpp
        tests/ReadBenchTests.cpp
        tests/ReadCapsTests.cpp
        tests/ReadRouteTests.cpp
        tests/ReadScheduleTests.cpp
        tests/HostImportTests.cpp
        tests/PairedTests.cpp
        tests/ToolTests.cpp
        tests/EngineTests.cpp
        tests/DenseTests.cpp
        tests/GgufTests.cpp
        tests/GgufEngineTests.cpp
        tests/GpuStepTests.cpp
        tests/GpuEngineTests.cpp
        tests/ExpertStoreTests.cpp
        tests/ProfileTests.cpp
        tests/ModelTests.cpp)
    target_link_libraries(localmind_tests PRIVATE localmind_api localmind_core WebFront::Bdd)
    target_compile_definitions(localmind_tests PRIVATE LOCALMIND_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data" LOCALMIND_VERSION_TEXT="${PROJECT_VERSION}")
    localmind_enable_cache(localmind_tests)
    if(WIN32)
        target_sources(localmind_tests PRIVATE src/app/utf8.manifest)
    endif()
    # The run with the real model (LOCALMIND_TEST_MODEL) reads thousands of tokens on the CPU by default: the timeout lets it finish.
    # A Vulkan device times its tiles when it opens (docs/adr/0076), and most GPU scenarios open several: they are given the default
    # threshold (Program::tilesFrom), which changes no result, and one scenario takes it back to test the timing (docs/adr/0129).
    # Opening it also makes some 130 pipelines, of which a scenario runs a few: each is made at its first use instead, which changes
    # no result either, and one scenario opens its adapters as the application does (docs/adr/0185).
    webfront_bdd_discover_tests(localmind_tests TEST_PREFIX "LocalMind." PROPERTIES TIMEOUT 7200
        ENVIRONMENT "LOCALMIND_TILES_FROM=8;LOCALMIND_LATE_PIPELINES=1")
    # That scenario runs alone: its times mean nothing beside others, and macOS aborts a submission that keeps a busy card too long
    # (kIOGPUCommandBufferCallbackErrorImpactingInteractivity), which loses the device. CTest reads this after the discovered cases,
    # and ignores a name it does not know: keep it the title in tests/GpuStepTests.cpp.
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/localmind_tests_alone.cmake"
        "set_tests_properties([==[LocalMind.Scenario: An adapter that times its tiles starts them within a tile, with the products of the CPU]==] PROPERTIES RUN_SERIAL TRUE)\n")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${CMAKE_CURRENT_BINARY_DIR}/localmind_tests_alone.cmake")

    # The native window on the real application (tests/window/WindowCheck.cpp). It needs a display and a web engine, so it is
    # no CTest scenario: run it by hand, as the CI does.
    add_executable(localmind_window_check tests/window/WindowCheck.cpp)
    target_include_directories(localmind_window_check PRIVATE src/app)
    target_link_libraries(localmind_window_check PRIVATE localmind_api WebFront::WebFront)
    target_compile_definitions(localmind_window_check PRIVATE LOCALMIND_UI_DIR="${CMAKE_CURRENT_SOURCE_DIR}/ui"
        LOCALMIND_WINDOW_CHECK_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tests/window/check.js")
    webfront_use_native_window(localmind_window_check)
    webfront_embed_directory(localmind_window_check ui CLASS AppUI NAMESPACE lmui EXCLUDE "(^|/)[.]")
    webfront_disable_module_scan(localmind_window_check)
    localmind_enable_cache(localmind_window_check)
    if(WIN32)
        target_sources(localmind_window_check PRIVATE src/app/utf8.manifest)
    endif()
endif()
