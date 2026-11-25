# SPDX-License-Identifier: Apache-2.0
# Biren BR200 tests, built from biren/*.su by brcc via the SUPAToolkit CMake
# package. Mirrors cuda/CMakeLists.txt.

# SUPA_PATH is exported by brsw_set_env.sh and points at the SDK prefix
# holding cmake/Modules/SUPAToolkitConfig.cmake.
if (NOT DEFINED ENV{SUPA_PATH})
    message (FATAL_ERROR "SUPA_PATH not set. Run 'source <br200_install_path>/scripts/brsw_set_env.sh' first.")
endif ()
set (SUPAToolkit_DIR "$ENV{SUPA_PATH}/cmake/Modules")
find_package (SUPAToolkit REQUIRED)

set (TEST_GPU_SUFFIX ".su")

# brcc warns about size_t vs unsigned long long where the sources divide a
# size_t by the ULL-typed MiB/KiB macros. Both are 64-bit on BR200; silence
# it on the test targets only.
set (_biren_test_compile_options PRIVATE -Wno-format)

# --- test_regmem: memory registration lifecycle ---
add_supa_executable (test_regmem SOURCES test_regmem${TEST_GPU_SUFFIX})
add_dependencies (test_regmem libphoenix)
target_include_directories (test_regmem PRIVATE "${phoenix_include}")
target_link_libraries (test_regmem PRIVATE libphoenix SUPA::supart)
target_compile_definitions (test_regmem PRIVATE TEST_FILE="${TEST_FILE}")
target_compile_options (test_regmem ${_biren_test_compile_options})

# --- test_io: read/write correctness + performance ---
add_supa_executable (test_io SOURCES test_io${TEST_GPU_SUFFIX})
add_dependencies (test_io libphoenix)
target_include_directories (test_io PRIVATE "${phoenix_include}")
target_link_libraries (test_io PRIVATE libphoenix SUPA::supart)
target_compile_definitions (test_io PRIVATE TEST_FILE="${TEST_FILE}")
target_compile_options (test_io ${_biren_test_compile_options})

# --- test_batch: batch I/O (io_uring) correctness + performance ---
add_supa_executable (test_batch SOURCES test_batch${TEST_GPU_SUFFIX})
add_dependencies (test_batch libphoenix)
target_include_directories (test_batch PRIVATE "${phoenix_include}")
target_link_libraries (test_batch PRIVATE libphoenix SUPA::supart Threads::Threads)
target_compile_definitions (test_batch PRIVATE TEST_FILE="${TEST_FILE}")
target_compile_options (test_batch ${_biren_test_compile_options})

# --- test_stream: stream-ordered async I/O correctness (host-func model) ---
add_supa_executable (test_stream SOURCES test_stream${TEST_GPU_SUFFIX})
add_dependencies (test_stream libphoenix)
target_include_directories (test_stream PRIVATE "${phoenix_include}")
target_link_libraries (test_stream PRIVATE libphoenix SUPA::supart Threads::Threads)
target_compile_definitions (test_stream PRIVATE TEST_FILE="${TEST_FILE}")
target_compile_options (test_stream ${_biren_test_compile_options})
