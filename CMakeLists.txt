cmake_minimum_required(VERSION 3.16)

project(robust_linear_regression
        VERSION 1.0.0
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(robust_regression STATIC
    src/robust_regression.cpp
)
target_include_directories(robust_regression PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(robust_regression PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

add_executable(rr_cli src/cli.cpp)
target_link_libraries(rr_cli PRIVATE robust_regression)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rr_cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(test_robust tests/test_robust.cpp)
target_link_libraries(test_robust PRIVATE robust_regression)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_robust PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(bench_robust bench/bench_robust.cpp)
target_link_libraries(bench_robust PRIVATE robust_regression)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_robust PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_test(NAME robust_regression_tests COMMAND test_robust)
