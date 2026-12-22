# The HIP backend (Linux, AMD): only the headers of the HIP runtime are needed here. The runtime itself and its kernel compiler are
# opened when LocalMind runs, so that the executable starts on a machine without ROCm (docs/adr/0060). No ROCm compiler takes part in the build.
#
# localmind_find_hip(<variable>) sets <variable> to the include directory, or to an empty value with the reason in a status message.
function(localmind_find_hip out)
    set(${out} "" PARENT_SCOPE)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(STATUS "LocalMind: HIP is only supported on Linux, the HIP backend is disabled")
        return()
    endif()
    find_path(LOCALMIND_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS "$ENV{ROCM_PATH}/include" "$ENV{HIP_PATH}/include" /opt/rocm/include)
    if(NOT LOCALMIND_HIP_INCLUDE_DIR OR NOT EXISTS "${LOCALMIND_HIP_INCLUDE_DIR}/hip/hip_version.h")
        message(STATUS "LocalMind: the HIP headers were not found, the HIP backend is disabled")
        return()
    endif()
    file(STRINGS "${LOCALMIND_HIP_INCLUDE_DIR}/hip/hip_version.h" version REGEX "^#define HIP_VERSION_MAJOR +[0-9]+")
    string(REGEX REPLACE "[^0-9]" "" version "${version}")
    if(NOT version OR version LESS 7)
        message(STATUS "LocalMind: the HIP headers are older than version 7, the HIP backend is disabled")
        return()
    endif()
    message(STATUS "LocalMind: HIP backend with the headers of version ${version} (${LOCALMIND_HIP_INCLUDE_DIR})")
    set(${out} "${LOCALMIND_HIP_INCLUDE_DIR}" PARENT_SCOPE)
endfunction()
