cmake_minimum_required(VERSION 3.16)

project(stable_partition_batch VERSION 1.0.0 LANGUAGES CXX)

option(SPB_BUILD_TESTS "Build the stable partition batch tests" ON)
option(SPB_BUILD_BENCHMARKS "Build the throughput benchmark" ON)

add_library(spb INTERFACE)
add_library(spb::spb ALIAS spb)
target_include_directories(spb INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(spb INTERFACE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(spb INTERFACE Threads::Threads)

if(SPB_BUILD_TESTS)
  enable_testing()
  add_executable(spb_tests tests/test_stable_partition_batch.cpp)
  target_link_libraries(spb_tests PRIVATE spb::spb)
  add_test(NAME spb_tests COMMAND spb_tests)
endif()

if(SPB_BUILD_BENCHMARKS)
  add_executable(spb_benchmark benchmarks/stable_partition_benchmark.cpp)
  target_link_libraries(spb_benchmark PRIVATE spb::spb)
endif()

include(GNUInstallDirs)
install(TARGETS spb EXPORT spbTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT spbTargets
  FILE spbTargets.cmake
  NAMESPACE spb::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/spb)
