cmake_minimum_required(VERSION 3.21)
project(AeroSimLab VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# AeroSim Lab: one repository, one shared simulation engine (libaerosim),
# consumed by a headless runner, Python bindings and the Unreal Engine 5 app.
# The core has no dependency on Unreal, a GPU or CUDA.
# ---------------------------------------------------------------------------

option(AEROSIM_BUILD_TESTS   "Build the core unit and integration tests" ON)
option(AEROSIM_BUILD_PYTHON  "Build the pybind11 Python module"          ON)
option(AEROSIM_BUILD_HEADLESS "Build the headless command-line runner"  ON)
option(AEROSIM_FETCH_DEPS    "Download Eigen/JSON/pybind11 when not installed" ON)
option(AEROSIM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors"   OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)     # the static core is linked into the Python module
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(Dependencies)

if(AEROSIM_BUILD_TESTS)
  enable_testing()
endif()
add_subdirectory(core)
if(AEROSIM_BUILD_HEADLESS)
  add_subdirectory(apps/headless)
endif()
if(AEROSIM_BUILD_PYTHON)
  add_subdirectory(python)
endif()
if(AEROSIM_BUILD_TESTS)
  add_subdirectory(core/tests)
endif()
