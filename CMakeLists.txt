cmake_minimum_required(VERSION 3.16)
project(GeneralTransistor VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  add_compile_options(/O2 /W3 /EHsc)
else()
  add_compile_options(-O2 -Wall -Wextra -Wno-unused-parameter)
endif()

option(GT_BUILD_HYPER "Build the hypervisor/emulator foundation" ON)

# ---------------------------------------------------------------------------
# Hypervisor / emulator foundation.  The guest VM workload links this into the
# fabric simulator; the standalone CLI and test binaries remain available.
# ---------------------------------------------------------------------------
if(GT_BUILD_HYPER)
  set(GT_HYPER_SOURCES
      hyper/src/mmu.cpp
      hyper/src/vfs.cpp
      hyper/src/syscall.cpp
      hyper/src/cpu_riscv.cpp
      hyper/src/cpu_x86.cpp
      hyper/src/cpu_arm64.cpp
      hyper/src/hypervisor.cpp
      hyper/src/devices.cpp)

  add_library(gt_hyper STATIC ${GT_HYPER_SOURCES})
  target_include_directories(gt_hyper PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}/hyper/include)

  add_executable(gt_hyper_test hyper/tests/test_hyper.cpp)
  target_link_libraries(gt_hyper_test PRIVATE gt_hyper)
  set_target_properties(gt_hyper_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

  add_executable(gt_hyper_cli hyper/src/cli.cpp)
  target_link_libraries(gt_hyper_cli PRIVATE gt_hyper)
  set_target_properties(gt_hyper_cli PROPERTIES
      OUTPUT_NAME "gt_hyper_cli"
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

  # Instruction-level differential probe (driven by tools/x86fuzz.py).
  add_executable(gt_x86_probe hyper/tests/x86_probe.cpp)
  target_link_libraries(gt_x86_probe PRIVATE gt_hyper)
  set_target_properties(gt_x86_probe PROPERTIES
      OUTPUT_NAME "gt_x86_probe"
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

  if(MINGW)
    target_link_options(gt_hyper_test PRIVATE -static)
    target_link_options(gt_hyper_cli PRIVATE -static)
    target_link_options(gt_x86_probe PRIVATE -static)
  endif()

  enable_testing()
  add_test(NAME gt_hyper_test COMMAND gt_hyper_test)
endif()

# ---------------------------------------------------------------------------
# Host probe / auto-spec selection.
# ---------------------------------------------------------------------------
add_library(gt_system STATIC src/system.cpp)
target_include_directories(gt_system PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Fabric simulator.
# ---------------------------------------------------------------------------
set(GT_SOURCES
    src/device.cpp
    src/workload.cpp
    src/vm_workload.cpp
    src/popos_guest.cpp
    src/display.cpp
    src/engine.cpp)

add_library(gt_impl STATIC ${GT_SOURCES})
target_include_directories(gt_impl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gt_impl PUBLIC gt_system)
if(GT_BUILD_HYPER)
  target_link_libraries(gt_impl PUBLIC gt_hyper)
  target_compile_definitions(gt_impl PRIVATE GT_HAS_HYPER=1)
endif()

add_library(gt_core SHARED src/capi.cpp)
target_link_libraries(gt_core PRIVATE gt_impl)
target_include_directories(gt_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(gt_core PROPERTIES
    OUTPUT_NAME "gt_core"
    PREFIX ""
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(gt_core_cli src/main.cpp)
target_link_libraries(gt_core_cli PRIVATE gt_impl)
set_target_properties(gt_core_cli PROPERTIES
    OUTPUT_NAME "gt_core_cli"
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# keep the shared core dependency free: no MinGW runtime DLLs required
if(MINGW)
  target_link_options(gt_core PRIVATE -static)
  target_link_options(gt_core_cli PRIVATE -static)
endif()

install(TARGETS gt_core gt_core_cli RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
