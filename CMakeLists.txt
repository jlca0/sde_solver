cmake_minimum_required(VERSION 3.15)
project(euler_maruyama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development)

# Ayuda a CMake/VS Code a encontrar pybind11 del entorno activo si no se pasó pybind11_DIR
if(NOT DEFINED pybind11_DIR AND DEFINED Python_EXECUTABLE)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _pybind11_cmakedir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_pybind11_cmakedir)
    list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmakedir}")
  endif()
endif()

find_package(pybind11 CONFIG REQUIRED)
<<<<<<< HEAD
=======

# En macOS con AppleClang, intenta localizar libomp de Homebrew automáticamente
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "AppleClang")
  if(NOT DEFINED OpenMP_ROOT)
    execute_process(
      COMMAND brew --prefix libomp
      OUTPUT_VARIABLE _libomp_prefix
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_libomp_prefix AND EXISTS "${_libomp_prefix}/include/omp.h")
      set(OpenMP_ROOT "${_libomp_prefix}" CACHE PATH "" FORCE)
      set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_libomp_prefix}/include" CACHE STRING "" FORCE)
      set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
      set(OpenMP_omp_LIBRARY "${_libomp_prefix}/lib/libomp.dylib" CACHE FILEPATH "" FORCE)
    endif()
  endif()
endif()

find_package(OpenMP REQUIRED)
>>>>>>> 5758cd1 (build: autodetectar pybind11 y libomp en macOS en CMakeLists.txt)

pybind11_add_module(sde cpp/main.cpp)

set_target_properties(sde PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/py
)