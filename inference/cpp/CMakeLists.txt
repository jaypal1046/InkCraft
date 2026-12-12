cmake_minimum_required(VERSION 3.16)
project(inkcraft_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(inkcraft inkcraft.cpp)
add_library(inkcraft_core SHARED inkcraft.cpp)
target_compile_definitions(inkcraft_core PRIVATE INKCRAFT_SHARED)

if(MSVC)
    target_compile_options(inkcraft PRIVATE /O2)
    target_compile_options(inkcraft_core PRIVATE /O2)
else()
    target_compile_options(inkcraft PRIVATE -O3 -march=native)
    target_compile_options(inkcraft_core PRIVATE -O3 -march=native)
endif()
