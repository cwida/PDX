cmake_minimum_required(VERSION 3.26)
project(pdx_regression)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default: Release)" FORCE)
endif()

include(FetchContent)

FetchContent_Declare(pdx
    SOURCE_DIR ${PDX_SOURCE_DIR}
)
FetchContent_MakeAvailable(pdx)

add_executable(regression_benchmarks regression_benchmarks.cpp)
target_link_libraries(regression_benchmarks PRIVATE PDX::PDX)
