# The kernels of the Direct3D 12 backend (Windows): the dxc of the Windows SDK compiles them to DXIL during the build, and signs them with the
# dxil.dll beside it. The Direct3D 12 runtime is opened when LocalMind runs (docs/adr/0098).
#
# localmind_find_dxc(<variable>) sets <variable> to that compiler, or to an empty value with the reason in a status message. One found on the
# PATH is not taken: it may be too old for shader model 6.6, or leave the kernels unsigned, which Windows then refuses.
function(localmind_find_dxc out)
    set(${out} "" PARENT_SCOPE)
    if(NOT LOCALMIND_DXC)
        cmake_path(CONVERT "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin" TO_CMAKE_PATH_LIST kits)
        file(GLOB versions RELATIVE "${kits}" "${kits}/10.*")
        list(SORT versions COMPARE NATURAL ORDER DESCENDING)
        set(folders "")
        foreach(version IN LISTS versions)
            if(version VERSION_GREATER_EQUAL 10.0.20348)   # the first whose dxc knows shader model 6.6
                list(APPEND folders "${kits}/${version}/x64")
            endif()
        endforeach()
        find_program(LOCALMIND_DXC dxc PATHS ${folders} NO_DEFAULT_PATH)
    endif()
    if(NOT LOCALMIND_DXC)
        message(STATUS "LocalMind: no dxc in a Windows SDK 10.0.20348 or later, Direct3D 12 only lists the adapters")
        return()
    endif()
    set(${out} "${LOCALMIND_DXC}" PARENT_SCOPE)
endfunction()

# localmind_add_d3d12_kernels(<target> <definitions> <file.hlsl> <kernels...> [<file.hlsl> <kernels...>]...) compiles each kernel of each file
# with those definitions, and gives the target their code in d3d12_kernels.inc.
function(localmind_add_d3d12_kernels target definitions)
    list(TRANSFORM definitions PREPEND "-D")
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/d3d12")
    file(MAKE_DIRECTORY "${directory}")
    set(outputs "")
    set(arrays "")
    set(table "")
    foreach(item IN LISTS ARGN)
        if(item MATCHES "[.]hlsl$")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/${item}")
            cmake_path(GET source PARENT_PATH folder)
            continue()
        endif()
        set(code "${directory}/${item}.dxil")
        set(include "${code}.inc")
        add_custom_command(
            OUTPUT "${include}"
            COMMAND "${LOCALMIND_DXC}" -nologo -T cs_6_6 -E ${item} -HV 2021 -O3 -Gis -denorm preserve -WX ${definitions} -Fo "${code}" "${source}"
            COMMAND "${CMAKE_COMMAND}" -DINPUT=${code} -DOUTPUT=${include} -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            DEPENDS "${source}" "${folder}/common.hlsl" "${folder}/shared.hlsl" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpirv.cmake"
            COMMENT "Compiling Direct3D 12 kernel ${item}"
            VERBATIM)
        list(APPEND outputs "${include}")
        string(APPEND arrays "constexpr std::uint32_t ${item}Code[] = {\n#include \"${item}.dxil.inc\"\n};\n")
        string(APPEND table "    {\"${item}\", ${item}Code},\n")
    endforeach()
    file(CONFIGURE OUTPUT "${directory}/d3d12_kernels.inc" CONTENT "${arrays}constexpr Code codes[] = {\n${table}};\n" @ONLY)
    add_custom_target(${target}_d3d12_kernels DEPENDS ${outputs})
    add_dependencies(${target} ${target}_d3d12_kernels)
    target_include_directories(${target} PRIVATE "${directory}")
endfunction()
