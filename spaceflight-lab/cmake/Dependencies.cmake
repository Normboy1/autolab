# Everything is pinned by content hash. Eigen and nlohmann/json come from the system when installed.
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
  add_library(spacelab_eigen INTERFACE)
  target_include_directories(spacelab_eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
  add_library(Eigen3::Eigen ALIAS spacelab_eigen)
endif()

find_package(nlohmann_json 3.10 QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
  FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(json)
endif()

# D. Vallado's published SGP4, from the MIT-licensed python-sgp4. Not rewritten: the public elements are only right with this model.
FetchContent_Declare(sgp4 URL https://github.com/brandon-rhodes/python-sgp4/archive/refs/tags/2.24.tar.gz
  URL_HASH SHA256=8c0e09a429d022737d22cd565eb4a2f551575a53cd889d36399ef5dfbd246fee DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR none)
FetchContent_MakeAvailable(sgp4)
add_library(spacelab_sgp4 STATIC ${sgp4_SOURCE_DIR}/extension/SGP4.cpp)
target_include_directories(spacelab_sgp4 SYSTEM PUBLIC ${sgp4_SOURCE_DIR}/extension)
target_compile_options(spacelab_sgp4 PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)

if(SPACELAB_BUILD_TESTS)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
endif()

function(spacelab_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 $<$<BOOL:${SPACELAB_WERROR}>:/WX>)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
      -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion $<$<BOOL:${SPACELAB_WERROR}>:-Werror>)
  endif()
endfunction()
