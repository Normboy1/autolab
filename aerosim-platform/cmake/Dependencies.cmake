# Pinned by content hash. Eigen and nlohmann/json come from the system when installed.
include(FetchContent)
set(FETCHCONTENT_QUIET ON)

find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_package(Eigen3 5 QUIET NO_MODULE)
endif()
if(NOT TARGET Eigen3::Eigen)
  FetchContent_Declare(eigen URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR none)
  FetchContent_MakeAvailable(eigen)
  add_library(asp_eigen INTERFACE)
  target_include_directories(asp_eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
  add_library(Eigen3::Eigen ALIAS asp_eigen)
endif()

find_package(nlohmann_json 3.10 QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
  FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(json)
endif()

# JSBSim, LGPL 2.1. Only its library is built, not its program, Python module or documentation.
set(ASP_JSBSIM_VERSION 1.3.3)
FetchContent_Declare(jsbsim URL https://github.com/JSBSim-Team/jsbsim/archive/66f7fafc07fe13e7ede9db20873030fed2881713.tar.gz
  URL_HASH SHA256=6c1946eafa52b13411f3430e1f293394642b1852f79cdd79f57fd73bc44ec600 DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR none)
FetchContent_MakeAvailable(jsbsim)
set(BUILD_SHARED_LIBS OFF)
set(BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
add_subdirectory(${jsbsim_SOURCE_DIR} ${jsbsim_BINARY_DIR} EXCLUDE_FROM_ALL)
set(ASP_JSBSIM_DATA ${jsbsim_SOURCE_DIR})
add_library(asp_jsbsim INTERFACE)
target_link_libraries(asp_jsbsim INTERFACE libJSBSim)
target_include_directories(asp_jsbsim SYSTEM INTERFACE ${jsbsim_SOURCE_DIR}/src)

if(ASP_BUILD_TESTS)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
endif()

function(asp_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 $<$<BOOL:${ASP_WERROR}>:/WX>)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
      -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion $<$<BOOL:${ASP_WERROR}>:-Werror>)
  endif()
endfunction()
