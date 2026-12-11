cmake_minimum_required(VERSION 3.14)
project(bittranspose LANGUAGES CXX)

option(BITTRANSPOSE_BUILD_BENCH "Build the transpose performance benchmark" ON)

add_library(bittranspose INTERFACE)
target_include_directories(bittranspose INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(bittranspose INTERFACE cxx_std_17)

enable_testing()

add_executable(bittranspose_test tests/test_bittranspose.cpp)
target_link_libraries(bittranspose_test PRIVATE bittranspose)
target_include_directories(bittranspose_test PRIVATE tests)
add_test(NAME bittranspose_test COMMAND bittranspose_test)

add_executable(bittranspose_api_test tests/test_api.cpp)
target_link_libraries(bittranspose_api_test PRIVATE bittranspose)
add_test(NAME bittranspose_api_test COMMAND bittranspose_api_test)

if(BITTRANSPOSE_BUILD_BENCH)
    add_executable(bittranspose_bench bench/bench_bittranspose.cpp)
    target_link_libraries(bittranspose_bench PRIVATE bittranspose)
endif()
