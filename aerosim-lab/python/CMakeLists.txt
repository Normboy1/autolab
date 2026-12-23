pybind11_add_module(_core MODULE bindings.cpp)
target_link_libraries(_core PRIVATE aerosim nlohmann_json::nlohmann_json)
# Build in-tree so `PYTHONPATH=python python -c "import aerosim"` works after a CMake build;
# `pip install .` (scikit-build-core) installs it into site-packages instead.
if(NOT SKBUILD)
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/aerosim
                                         LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/aerosim
                                         LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_CURRENT_SOURCE_DIR}/aerosim)
else()
  install(TARGETS _core DESTINATION aerosim)
endif()

if(AEROSIM_BUILD_TESTS AND NOT SKBUILD)
  add_test(NAME python COMMAND ${Python_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  set_tests_properties(python PROPERTIES ENVIRONMENT
    "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR};AEROSIM_DATA=${PROJECT_SOURCE_DIR}/data")
endif()
