# SPDX-License-Identifier: LGPL-2.1-or-later
cmake_minimum_required(VERSION 3.24)
project(gmx_metal VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "gmx_metal requires macOS")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Embed the Metal source in the library; it is compiled at runtime by
# MTLDevice newLibraryWithSource, so no offline Metal toolchain is needed.
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/kernels/nonbonded.metal)
set(KERNEL_HDR ${CMAKE_CURRENT_BINARY_DIR}/generated/nonbonded_metal_source.h)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${KERNEL_SRC})
file(READ ${KERNEL_SRC} KERNEL_TEXT)
file(WRITE ${KERNEL_HDR}
  "#pragma once\nstatic const char* kNonbondedMetalSource = R\"GMXMETAL(${KERNEL_TEXT})GMXMETAL\";\n")

add_library(gmx_metal
  src/nonbonded_metal.mm
  src/reference.cpp)
target_include_directories(gmx_metal
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_compile_options(gmx_metal PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(gmx_metal PUBLIC "-framework Metal" "-framework Foundation")

include(CTest)
if(BUILD_TESTING)
  add_executable(test_nonbonded tests/test_nonbonded.cpp)
  target_link_libraries(test_nonbonded PRIVATE gmx_metal)
  add_test(NAME metal_nonbonded_3k  COMMAND test_nonbonded 3000)
  add_test(NAME metal_nonbonded_30k COMMAND test_nonbonded 30000)
  set_tests_properties(metal_nonbonded_3k metal_nonbonded_30k PROPERTIES SKIP_RETURN_CODE 77)
endif()
