cmake_minimum_required(VERSION 3.16)
project(aibox_engine LANGUAGES CXX)

option(AIBOX_FAKE_NPU "Build without RKNN (fake NPU with deterministic boxes, for x86 protocol tests)" OFF)
# Layer 2 (docs/SECURITY_PACKAGING.md): encrypted .cixe models are a pi6 (NOE) feature; the pi5 RKNN loader has no
# decrypt hook yet, so keep this OFF on RK3588.
option(AIBOX_ENCRYPTED_MODELS "Decrypt .cixe models into memfd at load (Layer 2, needs libcrypto; pi6 only)" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_executable(aibox-engine
  src/main.cpp
  src/camera.cpp
  src/npu.cpp
  src/scheduler.cpp
  src/crop.cpp
  src/cpu_model.cpp
  src/image.cpp
  src/snapshot.cpp
  src/mppjpeg.cpp
  src/dmabuf.cpp
  src/vdec.cpp
  src/mvx.cpp
  src/osd.cpp
  src/models/model.cpp
  src/models/yolo_det.cpp
  src/models/face.cpp
  src/models/plate.cpp
  src/models/stub.cpp)
target_compile_features(aibox-engine PRIVATE cxx_std_17)
target_include_directories(aibox-engine PRIVATE src third_party)
target_link_libraries(aibox-engine PRIVATE Threads::Threads)

# Snapshots: libjpeg(-turbo) if present, else the vendored stb_image_write.h
find_package(JPEG)
if(JPEG_FOUND)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_HAVE_LIBJPEG)
  target_link_libraries(aibox-engine PRIVATE JPEG::JPEG)
  message(STATUS "aibox-engine: JPEG via libjpeg")
else()
  message(STATUS "aibox-engine: JPEG via stb_image_write (libjpeg not found)")
endif()

if(AIBOX_FAKE_NPU)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_FAKE_NPU)
  target_compile_options(aibox-engine PRIVATE -O2 -Wall -Wextra)
else()
  # RK3588 (Cortex-A76/A55): RKNN runtime /usr/lib/librknnrt.so (header vendored in third_party/rknn)
  target_compile_options(aibox-engine PRIVATE -O3 -march=armv8.2-a+dotprod -Wall -Wextra)
  find_library(RKNNRT rknnrt PATHS /usr/lib /usr/lib/aarch64-linux-gnu REQUIRED)
  target_link_libraries(aibox-engine PRIVATE ${RKNNRT})
endif()

if(AIBOX_ENCRYPTED_MODELS)
  target_sources(aibox-engine PRIVATE src/model_crypt.cpp)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_ENCRYPTED_MODELS)
  find_package(OpenSSL REQUIRED)
  target_link_libraries(aibox-engine PRIVATE OpenSSL::Crypto)
  message(STATUS "aibox-engine: Layer 2 encrypted-model loading ENABLED (.cixe -> memfd)")
endif()

# In-process MPP decode + RGA (src/vdec.cpp): libavcodec with *_rkmpp (rockchip ffmpeg, libavcodec-dev) + librga-dev.
# Off -> every camera uses the 2-stage ffmpeg pipeline.
find_package(PkgConfig)
if(PkgConfig_FOUND)
  pkg_check_modules(LIBAV IMPORTED_TARGET libavformat libavcodec libavutil)
endif()
find_library(RGA_LIB rga)
find_path(RGA_INC rga/im2d.h)
if(NOT AIBOX_FAKE_NPU AND LIBAV_FOUND AND RGA_LIB AND RGA_INC)
  option(AIBOX_LIBAV "In-process MPP decode via libavcodec + RGA" ON)
else()
  option(AIBOX_LIBAV "In-process MPP decode via libavcodec + RGA" OFF)
endif()
if(AIBOX_LIBAV)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_HAVE_LIBAV)
  target_link_libraries(aibox-engine PRIVATE PkgConfig::LIBAV ${RGA_LIB})
  message(STATUS "aibox-engine: in-process MPP decode + RGA (libav ${LIBAV_libavcodec_VERSION})")
else()
  message(STATUS "aibox-engine: ffmpeg pipeline decode only (no libav-dev / librga-dev)")
endif()

# Snapshot JPEGs of NV12 frames on the VEPU's jpege cores (src/mppjpeg.cpp): librockchip-mpp-dev
find_library(MPP_LIB rockchip_mpp)
find_path(MPP_INC rockchip/rk_mpi.h)
if(NOT AIBOX_FAKE_NPU AND MPP_LIB AND MPP_INC)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_HAVE_MPP)
  target_link_libraries(aibox-engine PRIVATE ${MPP_LIB})
  message(STATUS "aibox-engine: hardware JPEG snapshots (MPP)")
else()
  message(STATUS "aibox-engine: snapshots via libjpeg only (no librockchip-mpp-dev)")
endif()

# CPU models (manifest `runtime: cpu`, src/cpu_model.cpp): ONNX Runtime 1.22 C++ API (vendored headers in
# third_party/onnxruntime, ORT_API_VERSION 22) + libonnxruntime (pi6: package cix-npu-onnxruntime; pi5: stock aarch64 build in /opt/onnxruntime), plain CPU
# execution provider. Not found -> the engine still builds; such models fail to load with "cpu runtime unavailable".
set(AIBOX_ORT_DIR /opt/onnxruntime/lib CACHE PATH "where libonnxruntime.so* lives")
if(NOT AIBOX_FAKE_NPU)
  find_library(AIBOX_ORT_LIB NAMES onnxruntime libonnxruntime.so.1 libonnxruntime.so.1.22.0
               PATHS ${AIBOX_ORT_DIR} NO_DEFAULT_PATH)
endif()
if(AIBOX_ORT_LIB)
  target_compile_definitions(aibox-engine PRIVATE AIBOX_HAVE_ORT)
  target_include_directories(aibox-engine SYSTEM PRIVATE third_party/onnxruntime/include)
  target_link_libraries(aibox-engine PRIVATE ${AIBOX_ORT_LIB})
  set_property(TARGET aibox-engine APPEND PROPERTY BUILD_RPATH ${AIBOX_ORT_DIR})
  set_property(TARGET aibox-engine APPEND PROPERTY INSTALL_RPATH ${AIBOX_ORT_DIR})
  message(STATUS "aibox-engine: CPU models via ONNX Runtime (${AIBOX_ORT_LIB})")
else()
  message(STATUS "aibox-engine: no ONNX Runtime in ${AIBOX_ORT_DIR}: runtime cpu models report 'cpu runtime unavailable'")
endif()

# Unit checks of the header-only crop policies (no NPU, not built by default):
#   cmake --build build --target attr_gate_test plate_gate_test helmet_gate_test && build/attr_gate_test && build/plate_gate_test
#   && build/helmet_gate_test
foreach(t attr_gate_test plate_gate_test helmet_gate_test)
  add_executable(${t} EXCLUDE_FROM_ALL tests/${t}.cpp)
  target_compile_features(${t} PRIVATE cxx_std_17)
  target_include_directories(${t} PRIVATE src)
  target_compile_options(${t} PRIVATE -O2 -Wall -Wextra)
endforeach()

install(TARGETS aibox-engine RUNTIME DESTINATION bin)
