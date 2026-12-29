# The CUDA backend (Linux and Windows, NVIDIA): the headers of the toolkit and its library nvrtc, which compiles the kernels during the
# build. The driver, which holds the CUDA API, is opened when LocalMind runs, so that the executable starts on a machine without an NVIDIA
# card (docs/adr/0077).
#
# localmind_find_cuda(<variable>) sets <variable> to the include directory, or to an empty value with the reason in a status message.
function(localmind_find_cuda out)
    set(${out} "" PARENT_SCOPE)
    if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
        message(STATUS "LocalMind: CUDA is only supported on Linux and Windows, the CUDA backend is disabled")
        return()
    endif()
    find_path(LOCALMIND_CUDA_INCLUDE_DIR cuda.h HINTS "$ENV{CUDA_PATH}/include" "$ENV{CUDA_HOME}/include" /usr/local/cuda/include)
    if(NOT LOCALMIND_CUDA_INCLUDE_DIR)
        message(STATUS "LocalMind: the CUDA headers were not found, the CUDA backend is disabled")
        return()
    endif()
    # nvrtc may be packaged apart from cuda.h.
    find_path(LOCALMIND_NVRTC_INCLUDE_DIR nvrtc.h HINTS "${LOCALMIND_CUDA_INCLUDE_DIR}" "$ENV{CUDA_PATH}/include" "$ENV{CUDA_HOME}/include" /usr/local/cuda/include)
    find_library(LOCALMIND_NVRTC_LIBRARY nvrtc HINTS "${LOCALMIND_CUDA_INCLUDE_DIR}/../lib/x64" "${LOCALMIND_CUDA_INCLUDE_DIR}/../lib" "${LOCALMIND_CUDA_INCLUDE_DIR}/../lib64")
    if(NOT LOCALMIND_NVRTC_INCLUDE_DIR OR NOT LOCALMIND_NVRTC_LIBRARY)
        message(STATUS "LocalMind: nvrtc was not found, the CUDA backend is disabled")
        return()
    endif()
    file(STRINGS "${LOCALMIND_CUDA_INCLUDE_DIR}/cuda.h" version REGEX "^#define CUDA_VERSION +[0-9]+")
    string(REGEX REPLACE "[^0-9]" "" version "${version}")
    if(NOT version OR version LESS 12000)
        message(STATUS "LocalMind: the CUDA headers are older than version 12, the CUDA backend is disabled")
        return()
    endif()
    math(EXPR major "${version} / 1000")
    math(EXPR minor "${version} % 1000 / 10")
    message(STATUS "LocalMind: CUDA backend with the headers of version ${major}.${minor} (${LOCALMIND_CUDA_INCLUDE_DIR})")
    set(${out} "${LOCALMIND_CUDA_INCLUDE_DIR}" PARENT_SCOPE)
endfunction()

# localmind_add_cuda_kernels(<target> <rows> <sources...>) compiles the kernels, joined in the order given, for each generation of cards the
# toolkit knows, and gives the target their code in cuda_kernels.inc. <rows>: of a matrix, that one workgroup computes.
function(localmind_add_cuda_kernels target rows)
    set(compiler ${target}_cuda_compiler)
    add_executable(${compiler} "${CMAKE_CURRENT_SOURCE_DIR}/src/core/cuda/CudaKernels.cpp")
    set_target_properties(${compiler} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    target_include_directories(${compiler} SYSTEM PRIVATE "${LOCALMIND_NVRTC_INCLUDE_DIR}")
    target_link_libraries(${compiler} PRIVATE "${LOCALMIND_NVRTC_LIBRARY}")
    set(run "$<TARGET_FILE:${compiler}>")
    if(WIN32)   # its libraries are beside the programs of the toolkit: in bin up to CUDA 12, in bin/x64 since
        cmake_path(CONVERT "${LOCALMIND_CUDA_INCLUDE_DIR}/../bin" TO_NATIVE_PATH_LIST programs NORMALIZE)
        cmake_path(CONVERT "${LOCALMIND_CUDA_INCLUDE_DIR}/../bin/x64" TO_NATIVE_PATH_LIST programs64 NORMALIZE)
        set(run "${CMAKE_COMMAND}" -E env --modify "PATH=path_list_prepend:${programs}" --modify "PATH=path_list_prepend:${programs64}" "${run}")
    else()   # nvrtc opens another library of the toolkit, by its name alone
        cmake_path(GET LOCALMIND_NVRTC_LIBRARY PARENT_PATH libraries)
        set(run "${CMAKE_COMMAND}" -E env --modify "LD_LIBRARY_PATH=path_list_append:${libraries}" "${run}")
    endif()
    set(include "${CMAKE_CURRENT_BINARY_DIR}/cuda/cuda_kernels.inc")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cuda")
    set(sources "")
    foreach(source IN LISTS ARGN)
        list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    endforeach()
    add_custom_command(
        OUTPUT "${include}"
        COMMAND ${run} "${include}" ${rows} ${sources}
        DEPENDS ${sources} ${compiler}
        COMMENT "Compiling the CUDA kernels"
        VERBATIM)
    add_custom_target(${target}_cuda_kernels DEPENDS "${include}")
    add_dependencies(${target} ${target}_cuda_kernels)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/cuda")
endfunction()
