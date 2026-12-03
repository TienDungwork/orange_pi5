cmake_minimum_required(VERSION 3.16)
project(aibox_core CXX)

# aibox-core: the C++ port of the Python runner (rules, events, enrollment; engine over stdio, API over HTTP).
# Native build on the box (Debian 12 aarch64): apt install cmake g++ libcurl4-openssl-dev [libturbojpeg0-dev]
#   cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release && cmake --build core/build -j4
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(AIBOX_CORE_TESTS "build the unit tests" ON)
option(AIBOX_CORE_STRICT "-Wall -Wextra -Wconversion -Wshadow -Werror on our code (third_party is -isystem)" ON)
set(AIBOX_CORE_TURBOJPEG "AUTO" CACHE STRING "use libturbojpeg for JPEG (ON / OFF / AUTO); OFF = stb_image")
set(AIBOX_CORE_SANITIZE "" CACHE STRING "sanitizer build: asan (ASan + UBSan) | tsan | empty")
option(AIBOX_CORE_LIBFUZZER "build the libFuzzer target (clang)" OFF)
option(AIBOX_CORE_STATIC "link libturbojpeg, libstdc++ and libgcc statically (deploy to a box without them)" OFF)

find_package(Threads REQUIRED)
find_package(CURL REQUIRED)

set(AIBOX_TJ_LIB "")
if(NOT AIBOX_CORE_TURBOJPEG STREQUAL "OFF")
  find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h)
  if(AIBOX_CORE_STATIC)
    find_library(TURBOJPEG_LIBRARY NAMES libturbojpeg.a)
  else()
    find_library(TURBOJPEG_LIBRARY NAMES turbojpeg libturbojpeg.so.0)
  endif()
  if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    set(AIBOX_TJ_LIB ${TURBOJPEG_LIBRARY})
    message(STATUS "aibox-core: JPEG via libturbojpeg (${TURBOJPEG_LIBRARY})")
  elseif(AIBOX_CORE_TURBOJPEG STREQUAL "ON")
    message(FATAL_ERROR "libturbojpeg not found")
  endif()
endif()
if(NOT AIBOX_TJ_LIB)
  message(STATUS "aibox-core: JPEG via stb_image / stb_image_write")
endif()

set(AIBOX_CORE_MOSQUITTO "AUTO" CACHE STRING "use libmosquitto for MQTT (ON / OFF / AUTO); without it a null bus")
find_path(MOSQUITTO_INCLUDE mosquitto.h)
find_library(MOSQUITTO_LIB NAMES mosquitto)

set(WARN -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
if(AIBOX_CORE_STRICT)
  list(APPEND WARN -Wconversion -Wshadow -Werror)
endif()
# GCC 11 (Ubuntu 22.04 on the Orange Pi 5) reports -Wmaybe-uninitialized false positives on std::optional<vector>
# moves (core.cpp tracks); GCC 13 (pi6 / CI image) does not. Keep the warning, never as an error there.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
  list(APPEND WARN -Wno-error=maybe-uninitialized)
endif()

set(SAN_FLAGS "")
if(AIBOX_CORE_SANITIZE STREQUAL "asan")
  # float-cast-overflow is not part of -fsanitize=undefined in GCC (double -> int casts of config / box values)
  set(SAN_FLAGS -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=undefined,float-cast-overflow
      -fno-omit-frame-pointer)
elseif(AIBOX_CORE_SANITIZE STREQUAL "tsan")
  set(SAN_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
endif()

add_library(aibox_core_lib STATIC
  src/util.cpp src/geometry.cpp src/protocol.cpp src/process.cpp src/engine.cpp src/api.cpp src/settings.cpp
  src/capabilities.cpp src/attendance.cpp src/image.cpp src/annotate.cpp src/events.cpp src/faces.cpp
  src/liveview.cpp src/mqtt.cpp src/control_plane.cpp src/core.cpp src/counters.cpp src/trackshots.cpp src/npu_history.cpp
  src/rules/registry.cpp src/rules/base.cpp src/rules/face.cpp src/rules/camera_rules.cpp
  src/rules/zone.cpp src/rules/counting.cpp src/rules/analytics.cpp src/rules/people.cpp src/rules/plates.cpp
  src/rules/traffic.cpp src/rules/vehicle_attrs.cpp src/rules/vehicle_aioc.cpp
  src/aioc/plate_logic.cpp src/aioc/violation_logic.cpp
  src/vms/s3.cpp src/vms/vms_config.cpp src/vms/vms_encode.cpp src/vms/vms_plane.cpp src/vms/pacer.cpp)
target_include_directories(aibox_core_lib PUBLIC src)
target_include_directories(aibox_core_lib SYSTEM PUBLIC third_party)
target_link_libraries(aibox_core_lib PUBLIC CURL::libcurl Threads::Threads)
target_compile_options(aibox_core_lib PRIVATE ${WARN})
if(AIBOX_TJ_LIB)
  target_compile_definitions(aibox_core_lib PRIVATE AIBOX_HAVE_TURBOJPEG=1)
  target_include_directories(aibox_core_lib SYSTEM PRIVATE ${TURBOJPEG_INCLUDE_DIR})
  target_link_libraries(aibox_core_lib PUBLIC ${AIBOX_TJ_LIB})
endif()
if(NOT AIBOX_CORE_MOSQUITTO STREQUAL "OFF" AND MOSQUITTO_INCLUDE AND MOSQUITTO_LIB)
  message(STATUS "aibox-core: MQTT via libmosquitto (${MOSQUITTO_LIB})")
  target_compile_definitions(aibox_core_lib PRIVATE AIBOX_HAVE_MOSQUITTO=1)
  target_include_directories(aibox_core_lib SYSTEM PRIVATE ${MOSQUITTO_INCLUDE})
  target_link_libraries(aibox_core_lib PUBLIC ${MOSQUITTO_LIB})
elseif(AIBOX_CORE_MOSQUITTO STREQUAL "ON")
  message(FATAL_ERROR "libmosquitto not found")
else()
  message(STATUS "aibox-core: no libmosquitto, MQTT disabled")
endif()
if(SAN_FLAGS)
  if(AIBOX_CORE_SANITIZE STREQUAL "asan")
    # stbiw__jpg_writeBits left-shifts negative ints: well defined since C++20 and by every compiler, UB in C++17
    set_source_files_properties(src/image.cpp PROPERTIES COMPILE_OPTIONS "-fno-sanitize=shift-base")
  endif()
  target_compile_options(aibox_core_lib PUBLIC ${SAN_FLAGS})
  target_link_options(aibox_core_lib PUBLIC ${SAN_FLAGS})
endif()

add_executable(aibox-core src/main.cpp)
target_link_libraries(aibox-core PRIVATE aibox_core_lib)
if(AIBOX_CORE_STATIC)
  target_link_options(aibox-core PRIVATE -static-libstdc++ -static-libgcc)
endif()
target_compile_options(aibox-core PRIVATE ${WARN})

# replay: engine stdout JSON-lines + a runtime config -> decisions / events / engine commands (JSON lines)
add_executable(aibox-core-replay tools/replay.cpp)
target_link_libraries(aibox-core-replay PRIVATE aibox_core_lib)
target_compile_options(aibox-core-replay PRIVATE ${WARN})

# robustness: mutated engine lines / configs through the parser and the whole core (random loop; see tools/fuzz.cpp)
add_executable(aibox-core-fuzz tools/fuzz.cpp)
target_link_libraries(aibox-core-fuzz PRIVATE aibox_core_lib)
target_compile_options(aibox-core-fuzz PRIVATE ${WARN})
# random rule configs (every type) / polygons / engine lines through a real Core (ASan + UBSan runs)
add_executable(aibox-core-fuzz-rules tools/fuzz_rules.cpp)
target_link_libraries(aibox-core-fuzz-rules PRIVATE aibox_core_lib)
target_compile_options(aibox-core-fuzz-rules PRIVATE ${WARN})
if(AIBOX_CORE_LIBFUZZER)
  add_executable(aibox-core-libfuzzer tools/fuzz.cpp)
  target_compile_definitions(aibox-core-libfuzzer PRIVATE AIBOX_LIBFUZZER=1)
  target_compile_options(aibox-core-libfuzzer PRIVATE ${WARN} -fsanitize=fuzzer)
  target_link_options(aibox-core-libfuzzer PRIVATE -fsanitize=fuzzer)
  target_link_libraries(aibox-core-libfuzzer PRIVATE aibox_core_lib)
endif()

if(AIBOX_CORE_TESTS)
  enable_testing()
  add_executable(aibox-core-tests
    tests/test_main.cpp tests/test_geometry_protocol.cpp tests/test_capabilities.cpp tests/test_face_rules.cpp
    tests/test_attendance.cpp tests/test_events.cpp tests/test_liveview.cpp tests/test_api_config.cpp
    tests/test_core_engine.cpp tests/test_robustness.cpp tests/test_mqtt.cpp tests/test_face_f3.cpp
    tests/test_face_image.cpp tests/test_npu_history.cpp
    tests/test_rules_c2.cpp tests/test_rules_v05_c2.cpp tests/test_rules_v07.cpp tests/test_plates_v08.cpp
    tests/test_v09_c2.cpp tests/test_counters.cpp tests/test_rules_c3.cpp tests/test_plates_c3.cpp
    tests/test_trackshots.cpp tests/test_vehicle_attrs.cpp
    tests/test_logic_fixes.cpp tests/test_aioc_logic.cpp tests/test_aioc_rules.cpp
    tests/test_vms.cpp)
  target_link_libraries(aibox-core-tests PRIVATE aibox_core_lib)
  target_compile_options(aibox-core-tests PRIVATE ${WARN})
  target_compile_definitions(aibox-core-tests PRIVATE
    AIBOX_REPO_DIR="${CMAKE_CURRENT_SOURCE_DIR}/.." AIBOX_BUILD_DIR="${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME aibox-core-tests COMMAND aibox-core-tests)
endif()
