# Compiles the GLSL compute shaders to SPIR-V with glslc (Vulkan SDK) and embeds each as a C++ array of words:
# <name>.spv.inc holds "0x07230203, ..." for `const std::uint32_t code[] = { #include "<name>.spv.inc" };`.
function(localmind_add_shaders target)
    find_program(LOCALMIND_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
    if(NOT LOCALMIND_GLSLC)
        message(STATUS "LocalMind: glslc not found, the GPU engine is disabled")
        return()
    endif()
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${directory}")
    set(outputs "")
    foreach(source IN LISTS ARGN)
        get_filename_component(name "${source}" NAME_WE)
        set(spirv "${directory}/${name}.spv")
        set(include "${directory}/${name}.spv.inc")
        add_custom_command(
            OUTPUT "${include}"
            COMMAND "${LOCALMIND_GLSLC}" -O --target-env=vulkan1.1 -fshader-stage=compute -o "${spirv}" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
            COMMAND "${CMAKE_COMMAND}" -DINPUT=${spirv} -DOUTPUT=${include} -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            DEPENDS "${source}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            COMMENT "Compiling shader ${name}"
            VERBATIM)
        list(APPEND outputs "${include}")
    endforeach()
    add_custom_target(${target}_shaders DEPENDS ${outputs})
    add_dependencies(${target} ${target}_shaders)
    target_include_directories(${target} PRIVATE "${directory}")
    target_compile_definitions(${target} PRIVATE LOCALMIND_GPU_ENGINE=1)
endfunction()
