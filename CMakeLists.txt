cmake_minimum_required(VERSION 3.16)

project(text_rope LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(text_rope INTERFACE)
target_include_directories(text_rope INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

add_executable(test_rope tests/test_rope.cpp)
target_link_libraries(test_rope PRIVATE text_rope Threads::Threads)
target_compile_options(test_rope PRIVATE
    -Wall -Wextra -Wpedantic -O2)

add_executable(bench_rope benchmarks/bench_rope.cpp)
target_link_libraries(bench_rope PRIVATE text_rope Threads::Threads)
target_compile_options(bench_rope PRIVATE
    -Wall -Wextra -Wpedantic -O3)

enable_testing()
add_test(NAME text_rope_correctness COMMAND test_rope)

install(TARGETS text_rope DESTINATION include)
install(FILES include/text_rope/rope.hpp DESTINATION include/text_rope)
