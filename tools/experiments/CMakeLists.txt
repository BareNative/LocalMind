# Isolated experiments of #207 (docs/adr/0059): none of this is part of LocalMind, which stays in C++23.
#   cmake -S tools/experiments -B build-experiments -G Ninja -DSTDEXEC_SOURCE_DIR=<stdexec>
cmake_minimum_required(VERSION 3.31)

set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
project(LocalMindExperiments LANGUAGES CXX)

# The newest features are asked for under the draft of C++26; MSVC is given C++23 and says what it lacks.
if(MSVC)
    set(CMAKE_CXX_STANDARD 23)
else()
    set(CMAKE_CXX_STANDARD 26)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
option(EXPERIMENTS_NATIVE "Tune for the build machine, as LOCALMIND_NATIVE does" ON)
set(STDEXEC_SOURCE_DIR "" CACHE PATH "Sources of stdexec (the build of LocalMind has them in _deps/stdexec-src); empty: no sender experiment")

set(core ${CMAKE_CURRENT_SOURCE_DIR}/../../src/core)
add_library(experiment_core STATIC)
target_sources(experiment_core
    PUBLIC FILE_SET CXX_MODULES BASE_DIRS ${core} FILES ${core}/Kernels.cppm ${core}/Segment.cppm ${core}/Execution.cppm
    PRIVATE ${core}/KernelsGguf.cpp ${core}/KernelsW4A8.cpp ${core}/KernelsAttention.cpp)
target_link_libraries(experiment_core PUBLIC Threads::Threads)
if(NOT MSVC)
    set_source_files_properties(${core}/KernelsAttention.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # as in LocalMind
endif()
if(MSVC)
    target_compile_options(experiment_core PUBLIC /utf-8)
elseif(EXPERIMENTS_NATIVE)
    target_compile_options(experiment_core PUBLIC -march=native)
endif()

foreach(name IN ITEMS features simd_blocks accessors)
    add_executable(experiment_${name} ${name}.cpp)
    target_link_libraries(experiment_${name} PRIVATE experiment_core)
endforeach()
# GCC 16 stops with an internal compiler error on stdexec beside an imported module: Clang measures this one.
if(STDEXEC_SOURCE_DIR AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_executable(experiment_senders senders.cpp)
    target_include_directories(experiment_senders SYSTEM PRIVATE ${STDEXEC_SOURCE_DIR}/include)
    target_link_libraries(experiment_senders PRIVATE experiment_core)
endif()
