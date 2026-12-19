# cppmcache (https://github.com/ambroise-leclerc/cppmcache) is the compiler cache of LocalMind: it understands C++20
# named modules, which ccache and sccache do not. It is used as a compiler launcher when its binary is found.
#
#   -DLOCALMIND_CPPMCACHE=<path>   explicit binary
#   -DLOCALMIND_CPPMCACHE=OFF      build without a cache
set(LOCALMIND_CPPMCACHE "" CACHE STRING "Path of the cppmcache binary, empty to search for it, OFF to disable")

set(LOCALMIND_CPPMCACHE_PROGRAM "")
if(NOT LOCALMIND_CPPMCACHE STREQUAL "OFF")
    if(LOCALMIND_CPPMCACHE AND EXISTS "${LOCALMIND_CPPMCACHE}")
        set(LOCALMIND_CPPMCACHE_PROGRAM "${LOCALMIND_CPPMCACHE}")
    else()
        find_program(LOCALMIND_CPPMCACHE_FOUND cppmcache
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../cppmcache/build-gcc" "${CMAKE_CURRENT_SOURCE_DIR}/../cppmcache/build"
                  "$ENV{HOME}/.local/bin")
        if(LOCALMIND_CPPMCACHE_FOUND)
            set(LOCALMIND_CPPMCACHE_PROGRAM "${LOCALMIND_CPPMCACHE_FOUND}")
        endif()
    endif()
endif()

if(LOCALMIND_CPPMCACHE_PROGRAM)
    message(STATUS "LocalMind: compiler cache ${LOCALMIND_CPPMCACHE_PROGRAM}")
    if(MSVC)
        # /Zi is not cacheable: embed the debug information in the objects (/Z7).
        set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
    endif()
else()
    message(STATUS "LocalMind: cppmcache not found, building without a compiler cache")
endif()

# Puts the targets behind the cache. Per target, so that the dependencies fetched by CPM keep their own settings.
function(localmind_enable_cache)
    if(NOT LOCALMIND_CPPMCACHE_PROGRAM)
        return()
    endif()
    foreach(target IN LISTS ARGN)
        set_property(TARGET ${target} PROPERTY CXX_COMPILER_LAUNCHER "${LOCALMIND_CPPMCACHE_PROGRAM}")
    endforeach()
endfunction()
