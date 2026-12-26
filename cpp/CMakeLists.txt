cmake_minimum_required(VERSION 3.16)
project(ros_nav_cpp17 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

add_executable(test_cpp test_cpp.cpp)
add_test(NAME NavCpp17UnitTests COMMAND test_cpp)

add_executable(benchmark_cpp benchmark_cpp.cpp)
if(MSVC)
    target_compile_options(test_cpp PRIVATE /O2 /W4)
    target_compile_options(benchmark_cpp PRIVATE /O2 /W4)
else()
    target_compile_options(test_cpp PRIVATE -O3 -Wall -Wextra)
    target_compile_options(benchmark_cpp PRIVATE -O3 -Wall -Wextra)
endif()
