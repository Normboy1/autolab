cmake_minimum_required(VERSION 3.21)
project(AerosimPlatform VERSION 0.1.0 LANGUAGES C CXX)

option(ASP_BUILD_TESTS "Build the tests" ON)
option(ASP_WERROR "Treat warnings in this project's own code as errors" OFF)
set(ASP_SANITIZE "" CACHE STRING "Sanitizers to use, for example address,undefined or thread")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(ASP_SANITIZE)                       # before the dependencies, so that JSBSim is checked as well
  add_compile_options(-fsanitize=${ASP_SANITIZE} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${ASP_SANITIZE})
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(Dependencies)
find_package(Threads REQUIRED)

add_library(asp STATIC src/aircraft.cpp src/engine.cpp src/log.cpp src/orbit.cpp src/scenario.cpp src/thread_pool.cpp)
target_include_directories(asp PUBLIC include)
target_link_libraries(asp PUBLIC Eigen3::Eigen Threads::Threads PRIVATE nlohmann_json::nlohmann_json asp_jsbsim)
target_compile_definitions(asp PRIVATE ASP_VERSION="${PROJECT_VERSION}" ASP_SYSTEM="${CMAKE_SYSTEM_NAME}"
  ASP_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}" ASP_JSBSIM_VERSION="${ASP_JSBSIM_VERSION}" ASP_BUILD_KIND="$<CONFIG>")
add_executable(aerosim apps/aerosim.cpp)
target_link_libraries(aerosim PRIVATE asp nlohmann_json::nlohmann_json)
target_compile_definitions(aerosim PRIVATE ASP_JSBSIM_DATA="${ASP_JSBSIM_DATA}")
asp_warnings(asp)
asp_warnings(aerosim)

if(ASP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
