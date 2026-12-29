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

# The shaders of the cooperative matrices need a glslc that knows BF16 and E4M3 components, which that of an older SDK does not: they
# are tried first, and left out when it refuses one. `<source>@<NAME>` compiles it with that macro defined, to <source>_<name>. LOCALMIND_COOPMAT_SHADERS tells the code that they are there.
function(localmind_add_matrix_shaders target)
    find_program(LOCALMIND_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
    if(NOT LOCALMIND_GLSLC)
        return()
    endif()
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${directory}")
    foreach(variant IN LISTS ARGN)
        string(REPLACE "@" ";-D" macros "${variant}")
        list(POP_FRONT macros source)
        execute_process(COMMAND "${LOCALMIND_GLSLC}" ${macros} --target-env=vulkan1.2 -fshader-stage=compute -o "${directory}/trial.spv" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
                        RESULT_VARIABLE refused OUTPUT_QUIET ERROR_QUIET)
        if(refused)
            message(STATUS "LocalMind: this glslc has no BF16 or FP8 cooperative matrices, prompts are read without them")
            return()
        endif()
    endforeach()
    set(outputs "")
    foreach(variant IN LISTS ARGN)
        string(REPLACE "@" ";-D" macros "${variant}")
        list(POP_FRONT macros source)
        get_filename_component(name "${source}" NAME_WE)
        if(variant MATCHES "@(.+)$")
            string(TOLOWER "${name}_${CMAKE_MATCH_1}" name)
        endif()
        set(spirv "${directory}/${name}.spv")
        set(include "${directory}/${name}.spv.inc")
        add_custom_command(
            OUTPUT "${include}"
            COMMAND "${LOCALMIND_GLSLC}" ${macros} -O --target-env=vulkan1.2 -fshader-stage=compute -o "${spirv}" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
            COMMAND "${CMAKE_COMMAND}" -DINPUT=${spirv} -DOUTPUT=${include} -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            DEPENDS "${source}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            COMMENT "Compiling shader ${name}"
            VERBATIM)
        list(APPEND outputs "${include}")
    endforeach()
    add_custom_target(${target}_matrix_shaders DEPENDS ${outputs})
    add_dependencies(${target} ${target}_matrix_shaders)
    target_compile_definitions(${target} PRIVATE LOCALMIND_COOPMAT_SHADERS=1)
endfunction()
