cmake_minimum_required(VERSION 3.16)

project(batch_det4 VERSION 1.0.0 LANGUAGES CXX)

option(BD4_BUILD_TESTS "Build batch determinant tests" ON)
option(BD4_BUILD_BENCHMARKS "Build the throughput benchmark" ON)

add_library(bd4 INTERFACE)
add_library(bd4::bd4 ALIAS bd4)
target_include_directories(bd4 INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(bd4 INTERFACE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(bd4 INTERFACE Threads::Threads)

add_executable(bd4_cli src/main.cpp)
target_link_libraries(bd4_cli PRIVATE bd4::bd4)

if(BD4_BUILD_TESTS)
  enable_testing()
  add_executable(bd4_tests tests/test_batch_det4.cpp)
  target_link_libraries(bd4_tests PRIVATE bd4::bd4)
  add_test(NAME bd4_tests COMMAND bd4_tests)
endif()

if(BD4_BUILD_BENCHMARKS)
  add_executable(bd4_benchmark benchmarks/benchmark_batch_det4.cpp)
  target_link_libraries(bd4_benchmark PRIVATE bd4::bd4)
  target_compile_options(bd4_benchmark PRIVATE -O3)
endif()

include(GNUInstallDirs)
install(TARGETS bd4 EXPORT bd4Targets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT bd4Targets
  FILE bd4Targets.cmake
  NAMESPACE bd4::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bd4)
