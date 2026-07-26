cmake_minimum_required(VERSION 3.20)
project(cudss_uniform_batch_reproducer LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_package(cudss 0.8 REQUIRED)

add_executable(reproduce main.cpp)
target_compile_features(reproduce PRIVATE cxx_std_17)
target_link_libraries(reproduce PRIVATE cudss CUDA::cudart)
