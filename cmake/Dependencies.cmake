# WebFront (https://github.com/ambroise-leclerc/WebFront): the interface layer, header-only.
# A sibling checkout is used when present, otherwise the sources are fetched.
set(LOCALMIND_WEBFRONT_DIR "" CACHE PATH "Path of a WebFront checkout (empty: ../WebFront, then a download)")
set(LOCALMIND_WEBFRONT_TAG "develop" CACHE STRING "Git revision of WebFront when it is downloaded")

if(NOT LOCALMIND_WEBFRONT_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../WebFront/CMakeLists.txt")
    set(LOCALMIND_WEBFRONT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../WebFront")
endif()

if(LOCALMIND_WEBFRONT_DIR)
    message(STATUS "LocalMind: WebFront from ${LOCALMIND_WEBFRONT_DIR}")
    add_subdirectory("${LOCALMIND_WEBFRONT_DIR}" "${CMAKE_BINARY_DIR}/_webfront" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(WebFront
        GIT_REPOSITORY https://github.com/ambroise-leclerc/WebFront.git
        GIT_TAG ${LOCALMIND_WEBFRONT_TAG}
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(WebFront)
endif()
