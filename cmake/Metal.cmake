# The Metal backend (macOS): the frameworks come with the system, and Metal compiles the kernels when LocalMind runs, so that neither Xcode
# nor its Metal toolchain takes part in the build (docs/adr/0072).
#
# localmind_add_metal_kernels(<target> <sources...>) embeds the kernels, joined in the order given, as one string literal in
# metal_kernels.inc. Each file is a raw literal of its own; the compiler joins them.
function(localmind_add_metal_kernels target)
    set(include "${CMAKE_CURRENT_BINARY_DIR}/metal/metal_kernels.inc")
    set(sources "")
    foreach(source IN LISTS ARGN)
        list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    endforeach()
    string(REPLACE ";" "|" joined "${sources}")
    add_custom_command(
        OUTPUT "${include}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUTS=${joined}" "-DOUTPUT=${include}" -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedText.cmake"
        DEPENDS ${sources} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedText.cmake"
        COMMENT "Embedding the Metal kernels"
        VERBATIM)
    add_custom_target(${target}_metal_kernels DEPENDS "${include}")
    add_dependencies(${target} ${target}_metal_kernels)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/metal")
endfunction()
