cmake_minimum_required(VERSION 3.22)

project(SNNCudaEmnist
    VERSION 0.1.0
    DESCRIPTION "EMNIST letters training and testing with SNNCuda"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SNNCUDA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../SNNCuda" CACHE PATH
    "Path to a local SNNCuda checkout")

if(EXISTS "${SNNCUDA_SOURCE_DIR}/CMakeLists.txt")
    set(SNNCUDA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SNNCUDA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${SNNCUDA_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/snncuda")
else()
    find_package(SNNCuda CONFIG REQUIRED)
endif()

add_executable(snncuda_emnist
    src/main.cpp)

target_link_libraries(snncuda_emnist PRIVATE SNNCuda::snncuda)
target_compile_features(snncuda_emnist PRIVATE cxx_std_20)

target_compile_definitions(snncuda_emnist PRIVATE
    SNNCUDA_EMNIST_DEFAULT_DATA_DIR="/home/dean/repos/SNNFrame/data/EMNIST"
    SNNCUDA_EMNIST_DEFAULT_NETWORK="${CMAKE_CURRENT_SOURCE_DIR}/configs/emnist_letters.sonata.json")

if(MSVC)
    target_compile_options(snncuda_emnist PRIVATE /W4)
else()
    target_compile_options(snncuda_emnist PRIVATE -Wall -Wextra -Wpedantic)
endif()
