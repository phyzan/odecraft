cmake_minimum_required(VERSION 3.24)
project(odecraft LANGUAGES CXX)

option(ODECRAFT_RK4_DENSE "Enable accurate RK4 dense output for the RK4 solver (extra memory, slightly slower performance)" OFF)
option(ODECRAFT_NO_WARN "Disable ODE solver console warnings" OFF)
option(ODECRAFT_NO_NAN_CHECK "Disable NaN/inf checks on solver output for performance" OFF)
option(ODECRAFT_BUILD_TESTS "Build the Catch2 test suite in tests/ (fetches Catch2 unless it is installed)" OFF)

add_subdirectory(external/xdiff)

# ndspan and polybox are header-only without a CMakeLists of their own
add_library(odecraft_ndspan INTERFACE)
target_include_directories(odecraft_ndspan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/external/ndspan/include)

add_library(odecraft_polybox INTERFACE)
target_include_directories(odecraft_polybox INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/external/polybox/include)

# qhull (reentrant C library, e.g. libqhull-dev) backs the Delaunay triangulation that <odecraft/odecraft.hpp> includes
find_path(ODECRAFT_QHULL_INCLUDE_DIR libqhull_r/qhull_ra.h REQUIRED)
find_library(ODECRAFT_QHULL_LIBRARY qhull_r REQUIRED)

add_library(odecraft_qhull INTERFACE)
target_include_directories(odecraft_qhull INTERFACE ${ODECRAFT_QHULL_INCLUDE_DIR})
target_link_libraries(odecraft_qhull INTERFACE ${ODECRAFT_QHULL_LIBRARY})

add_library(odecraft INTERFACE)
add_library(odecraft::odecraft ALIAS odecraft)
target_include_directories(odecraft INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(odecraft INTERFACE cxx_std_20)
target_link_libraries(odecraft INTERFACE xdiff odecraft_ndspan odecraft_polybox odecraft_qhull)
target_compile_definitions(odecraft INTERFACE
    $<$<BOOL:${ODECRAFT_RK4_DENSE}>:ODECRAFT_RK4_DENSE>
    $<$<BOOL:${ODECRAFT_NO_WARN}>:ODECRAFT_NO_WARN>
    $<$<BOOL:${ODECRAFT_NO_NAN_CHECK}>:ODECRAFT_NO_NAN_CHECK>
)

# Building odecraft itself: a target compiling each header on its own (not built by default)
# gives compile_commands.json an entry for every header.
if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    file(GLOB_RECURSE ODECRAFT_HEADERS CONFIGURE_DEPENDS include/*.hpp)
    target_sources(odecraft INTERFACE FILE_SET HEADERS BASE_DIRS include FILES ${ODECRAFT_HEADERS})
    set_target_properties(odecraft PROPERTIES VERIFY_INTERFACE_HEADER_SETS ON)
endif()

if(ODECRAFT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
