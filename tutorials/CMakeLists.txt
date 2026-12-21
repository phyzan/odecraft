#===========================================================================================
#                        odecraft tutorials (standalone project)
#===========================================================================================
# Configure and build from this directory:
#
#     cmake -S . -B build && cmake --build build -j
#     ./build/Autodiff
#
# Or build just one: cmake --build build --target Autodiff
#
# Every *.cpp here is a self-contained example with its own main(), and each becomes an
# executable of the same name, linked to odecraft::odecraft.

cmake_minimum_required(VERSION 3.21...3.26)

project(odecraft_tutorials LANGUAGES CXX)

# clangd and most IDEs read build/compile_commands.json. See the note in the top-level
# CMakeLists for why this tests the empty value rather than definedness.
if(CMAKE_EXPORT_COMPILE_COMMANDS STREQUAL "")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

file(GLOB ODECRAFT_TUTORIAL_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# The library itself lives one level up. Building it here keeps this project self-contained.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_BINARY_DIR}/odecraft)

#-------------------------------------------------------------------------------------------

set(ODECRAFT_TUTORIAL_COMPILE_OPTIONS
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wno-sign-conversion
    -Wno-unused-parameter
    -fopenmp-simd
)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    list(APPEND ODECRAFT_TUTORIAL_COMPILE_OPTIONS -O0 -g3 -UNDEBUG)
else()
    list(APPEND ODECRAFT_TUTORIAL_COMPILE_OPTIONS -O3 -DNDEBUG -g0)
endif()

foreach(tutorial_src IN LISTS ODECRAFT_TUTORIAL_SOURCES)
    get_filename_component(tutorial_name ${tutorial_src} NAME_WE)

    add_executable(${tutorial_name} ${tutorial_src})
    target_link_libraries(${tutorial_name} PRIVATE odecraft::odecraft)
    target_compile_options(${tutorial_name} PRIVATE ${ODECRAFT_TUTORIAL_COMPILE_OPTIONS})
endforeach()

# ArbitraryPrecision runs the solvers on mpfr::mpreal, which the header-only odecraft::odecraft
# does not carry: it uses the system-wide mpreal.h (see the README) and links MPFR and GMP itself.
if(TARGET ArbitraryPrecision)
    find_library(MPFR_LIBRARY mpfr REQUIRED)
    find_library(GMP_LIBRARY gmp REQUIRED)
    target_link_libraries(ArbitraryPrecision PRIVATE ${MPFR_LIBRARY} ${GMP_LIBRARY})
endif()
