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
function(gmx_metal_embed_kernel source header symbol)
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/${source})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${src})
  file(READ ${src} text)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/${header}
    "#pragma once\nstatic const char* ${symbol} = R\"GMXMETAL(${text})GMXMETAL\";\n")
endfunction()
gmx_metal_embed_kernel(nonbonded.metal nonbonded_metal_source.h kNonbondedMetalSource)
gmx_metal_embed_kernel(nbnxm.metal     nbnxm_metal_source.h     kNbnxmMetalSource)

add_library(gmx_metal
  src/nonbonded_metal.mm
  src/reference.cpp
  src/nbnxm_metal.mm
  src/pairlist.cpp
  src/reference_nbnxm.cpp)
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
  add_executable(test_nbnxm tests/test_nbnxm.cpp)
  target_link_libraries(test_nbnxm PRIVATE gmx_metal)
  add_test(NAME metal_nbnxm_water_4.5k COMMAND test_nbnxm 1500)
  add_test(NAME metal_nbnxm_water_15k  COMMAND test_nbnxm 5000)

  add_executable(bench_nbnxm tests/bench_nbnxm.cpp)
  target_link_libraries(bench_nbnxm PRIVATE gmx_metal)

  set_tests_properties(metal_nonbonded_3k metal_nonbonded_30k
                       metal_nbnxm_water_4.5k metal_nbnxm_water_15k
                       PROPERTIES SKIP_RETURN_CODE 77)
endif()
