add_library(aerosim STATIC
  src/rigid_body.cpp
  src/environment.cpp
  src/propulsion.cpp
  src/vehicle.cpp
  src/control.cpp
  src/sensors.cpp
  src/terrain.cpp
  src/scene.cpp
  src/cinematic.cpp
  src/scenery.cpp
  src/racing.cpp
  src/telemetry.cpp
  src/simulation.cpp
  src/config.cpp
  src/autopilot.cpp
  src/mavlink.cpp
  src/net.cpp
  src/mavlink_bridge.cpp
)
add_library(aerosim::aerosim ALIAS aerosim)
target_include_directories(aerosim PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
find_package(Threads REQUIRED)
target_link_libraries(aerosim PUBLIC Eigen3::Eigen Threads::Threads PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(aerosim PUBLIC cxx_std_20)
target_compile_definitions(aerosim PUBLIC AEROSIM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
aerosim_warnings(aerosim)
if(MSVC)
  target_compile_definitions(aerosim PUBLIC _USE_MATH_DEFINES NOMINMAX)
endif()

install(TARGETS aerosim ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
if(WIN32)
  target_link_libraries(aerosim PUBLIC ws2_32)
endif()
