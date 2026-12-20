add_executable(aerosim-headless main.cpp)
target_link_libraries(aerosim-headless PRIVATE aerosim nlohmann_json::nlohmann_json)
aerosim_warnings(aerosim-headless)
install(TARGETS aerosim-headless RUNTIME DESTINATION bin)
if(AEROSIM_BUILD_TESTS)
  add_test(NAME headless_race COMMAND aerosim-headless --scenario scenarios/racing_aigp.json --autopilot gates
           --duration 120 --out ${CMAKE_CURRENT_BINARY_DIR}/headless_out --expect-finish)
  set_tests_properties(headless_race PROPERTIES ENVIRONMENT "AEROSIM_DATA=${PROJECT_SOURCE_DIR}/data")
endif()
