# TIM C++ unit tests
#
# Run from the TIM root, with parallelio (PIO) and AMReX installs on CMAKE_PREFIX_PATH:
#   ./build.sh --tests                              # build + install + ctest
# or with raw CMake:
#   cmake -S . -B build -DTIM_ADD_TEST_TARGETS=ON \
#         -DCMAKE_PREFIX_PATH="<amrex-install>;$NCAR_ROOT_PARALLELIO"
#   cmake --build build
#   ctest --test-dir build -L unit --output-on-failure
# or standalone -- just tim/cpp and its tests, without the full TIM/FMS build
#   cmake -S test_tim -B build -DCMAKE_PREFIX_PATH=<amrex-install>
#   cmake --build build && ctest --test-dir build -L unit
#
# Labels: `unit` runs every test case serially, one ctest entry per case;
# `mpi<N>` runs whole test executables on N MPI ranks (e.g. ctest -L mpi2).
# `large` runs tests that need several GiB of memory (ctest -L large). CI
# and ./build.sh --tests do not run them.
# A Debug build, or one configured with -DTIM_IO_CHECK_COLLECTIVE=ON, also
# tests the check that every compute rank makes each collective I/O call.

# Standalone configuration: provide what the top-level build provides
# otherwise. AMReX comes from CMAKE_PREFIX_PATH. tim/cpp resolves PIO for the
# io targets: an install on CMAKE_PREFIX_PATH / $PIO, or a libpioc source build.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.24)
  project(TIM_cpp_tests LANGUAGES C CXX)
  set(TIM_ENABLE_IO ON)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../tim/cpp" tim_cpp)
endif()

find_package(GTest QUIET)
if(NOT GTest_FOUND)
  if(TIM_FETCH_DEPS)
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
  else()
    message(FATAL_ERROR
      "GTest not found. Install GoogleTest or set CMAKE_PREFIX_PATH "
      "to include its install location, or configure with "
      "-DTIM_FETCH_DEPS=ON to download it automatically.")
  endif()
endif()
enable_testing()

# The tests that call PIO themselves link it directly: tim_io keeps it private.
# The imported target that tim/cpp found is not visible in this directory, so
# find it again (a no-op when PIO was built from source).
include("${CMAKE_CURRENT_SOURCE_DIR}/../tim/cpp/cmake/FindOrFetchPIO.cmake")

# tim_add_mpi_test(<target> RANKS <n>... [TIMEOUT <seconds>])
#   Run the whole test executable under the MPI launcher once per rank count,
#   as ctest entry <target>_np<n> with label mpi<n>. A failure under MPI is
#   often a hang, so every entry has a time limit: TIMEOUT, or 300 s.
function(tim_add_mpi_test target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "TIMEOUT" "RANKS")
  if(NOT arg_TIMEOUT)
    set(arg_TIMEOUT 300)
  endif()
  foreach(n IN LISTS arg_RANKS)
    add_test(NAME ${target}_np${n}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(${target}_np${n} PROPERTIES
      LABELS "mpi${n}" PROCESSORS ${n} TIMEOUT ${arg_TIMEOUT})
  endforeach()
endfunction()

# tim_add_abort_test(<case> [PROGRAM <target>] [IO_TYPE <type>] [RANKS <n>] [LARGE]
#                    EXPECT <regex>)
#   Run <target> <case> [<type>] on n ranks (2 by default), as ctest entry
#   <target>_<case>[_<type>] with label mpi<n>, or with label large when LARGE
#   is given. The target is test_tim_pio_abort by default. It passes when the
#   output matches EXPECT, fails when the program prints "NO ABORT", and is
#   skipped when it prints "SKIPPED". run_abort_test.cmake runs it, so that
#   each rank writes its output to a file and no message is lost when
#   MPI_Abort ends the job.
function(tim_add_abort_test case)
  cmake_parse_arguments(PARSE_ARGV 1 arg "LARGE" "PROGRAM;IO_TYPE;RANKS;EXPECT" "")
  if(NOT arg_PROGRAM)
    set(arg_PROGRAM test_tim_pio_abort)
  endif()
  set(name ${arg_PROGRAM}_${case})
  if(arg_IO_TYPE)
    string(APPEND name _${arg_IO_TYPE})
  endif()
  if(NOT arg_RANKS)
    set(arg_RANKS 2)
  endif()
  set(label mpi${arg_RANKS})
  if(arg_LARGE)
    set(label large)
  endif()
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} -DLOG=${CMAKE_CURRENT_BINARY_DIR}/abort_logs/${name}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_abort_test.cmake --
            ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${arg_RANKS} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:${arg_PROGRAM}> ${MPIEXEC_POSTFLAGS} ${case} ${arg_IO_TYPE})
  set_tests_properties(${name} PROPERTIES
    LABELS "${label}" PROCESSORS ${arg_RANKS} TIMEOUT 120
    PASS_REGULAR_EXPRESSION "${arg_EXPECT}"
    FAIL_REGULAR_EXPRESSION "NO ABORT"
    SKIP_REGULAR_EXPRESSION "SKIPPED")
endfunction()

if(AMReX_GPU_BACKEND STREQUAL "CUDA")
  enable_language(CUDA)
  set_source_files_properties(
    test_tim_main.cpp
    smoke/test_smoke.cpp
    runtime/test_runtime_owner.cpp
    runtime/test_runtime_guest.cpp
    domain/test_tim_domain.cpp
    time/test_tim_time.cpp
    coms_infra/test_tim_checksum.cpp
    coms_infra/test_tim_reductions.cpp
    PROPERTIES LANGUAGE CUDA)
endif()

add_executable(test_tim_smoke
  test_tim_main.cpp
  smoke/test_smoke.cpp
)

add_executable(test_tim_io_smoke
  io/test_tim_io_smoke.cpp
)

add_executable(test_tim_io_decomp
  io/test_tim_io_decomp.cpp
)

add_executable(test_tim_pio
  io/test_tim_pio.cpp
)

add_executable(test_tim_pio_abort
  io/test_tim_pio_abort.cpp
)

add_executable(test_tim_iosystem
  io/test_tim_iosystem.cpp
)

add_executable(test_tim_iosystem_abort
  io/test_tim_iosystem_abort.cpp
)

add_executable(test_tim_runtime_owner
  runtime/test_runtime_owner.cpp
)

add_executable(test_tim_runtime_guest
  runtime/test_runtime_guest.cpp
)

add_executable(test_tim_domain
  test_tim_main.cpp
  domain/test_tim_domain.cpp
)

add_executable(test_tim_time
  time/test_tim_time.cpp
)

add_executable(test_tim_checksum
  test_tim_main.cpp
  coms_infra/test_tim_checksum.cpp
)

add_executable(test_tim_reductions
  test_tim_main.cpp
  coms_infra/test_tim_reductions.cpp
)

target_link_libraries(test_tim_smoke
  GTest::gtest
  tim
)

# The AMReX-free layers link nothing above them: the io tests and test_tim_time
# are built without AMReX on their link or include lines.
target_link_libraries(test_tim_io_smoke
  GTest::gtest
  tim_io
  PIO::PIO_C
)

target_link_libraries(test_tim_pio
  GTest::gtest
  tim_io
  PIO::PIO_C
)

target_link_libraries(test_tim_pio_abort
  tim_io
  PIO::PIO_C
)

target_link_libraries(test_tim_iosystem
  GTest::gtest
  tim_io
  PIO::PIO_C
)

target_link_libraries(test_tim_iosystem_abort
  tim_io
  PIO::PIO_C
)

target_link_libraries(test_tim_io_decomp
  GTest::gtest_main
  tim_io
)

foreach(tim_test test_tim_runtime_owner test_tim_runtime_guest test_tim_domain)
  target_link_libraries(${tim_test}
    GTest::gtest
    tim
  )
endforeach()

target_link_libraries(test_tim_time
  GTest::gtest_main
  tim_base
)

target_link_libraries(test_tim_checksum
  GTest::gtest
  tim
)

target_link_libraries(test_tim_reductions
  GTest::gtest
  tim
)

include(GoogleTest)

gtest_discover_tests(test_tim_smoke
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_io_smoke
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_io_decomp
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_pio
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit" TIMEOUT 300)

gtest_discover_tests(test_tim_iosystem
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit" TIMEOUT 120)

gtest_discover_tests(test_tim_runtime_owner
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_runtime_guest
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_domain
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_time
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_checksum
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

gtest_discover_tests(test_tim_reductions
  DISCOVERY_MODE PRE_TEST
  PROPERTIES LABELS "unit")

foreach(tim_test test_tim_io_smoke test_tim_runtime_owner test_tim_runtime_guest
                 test_tim_domain test_tim_reductions)
  tim_add_mpi_test(${tim_test} RANKS 2)
endforeach()

tim_add_mpi_test(test_tim_pio RANKS 2 4)
tim_add_mpi_test(test_tim_iosystem RANKS 2 4 TIMEOUT 120)

# The cases in which TIM::pio must abort, one ctest entry each.
tim_add_abort_test(wrong_type
  EXPECT "write_distributed: the variable holds float values, and the decomposition is for double")
tim_add_abort_test(read_only_write
  EXPECT "write_distributed: the decomposition is from init_read_decomp")
tim_add_abort_test(short_buffer
  EXPECT "write_distributed: the buffer of compute rank 1 has 2 elements, but its map has 3")
tim_add_abort_test(record_on_fixed_dimension
  EXPECT "write_distributed: the variable's dimensions are .* the record dimension in front of them")
tim_add_abort_test(record_past_end
  EXPECT "read_distributed: record 5 is outside the variable's 1 records")
tim_add_abort_test(fill_not_int
  EXPECT "define_variable: the fill value -1e\\+34 is not a whole number in the range of int")
tim_add_abort_test(fill_beyond_float
  EXPECT "define_variable: the fill value 1e\\+39 is beyond the range of float")
tim_add_abort_test(region_past_end
  EXPECT "read_region: the region starts at .* which does not fit dimension 'i'")
tim_add_abort_test(closed_file
  EXPECT "sync_file: file 0 is not open")
tim_add_abort_test(free_io_system_with_open_file
  EXPECT "free_io_system: 1 files and 2 decompositions of the I/O system are still open")
tim_add_abort_test(max_pending_below_minus_one
  EXPECT "init_io_system: max_pending is -2; it must be -1 or more")
tim_add_abort_test(repeated_write_index
  EXPECT "init_decomp: the maps list the global element \\(0\\) \\(map entry 1\\) more than once")
# About 3 GiB of maps in all.
tim_add_abort_test(box_too_large RANKS 4 LARGE
  EXPECT "init_decomp: the maps list [0-9]+ entries, at most [0-9]+ on one compute rank")
tim_add_abort_test(missing_io_type
  EXPECT "create_file: this PIO build has no IoType::")
# A failed write while flushing buffered data is caught by TIM::pio, by
# PIO's own abort, or by MPI-IO, depending on the I/O type.
foreach(io_type pnetcdf netcdf netcdf4c netcdf4p)
  tim_add_abort_test(flush_failure IO_TYPE ${io_type}
    EXPECT "TIM::pio::(sync|close)_file: .*failed|Abort with message")
endforeach()
if(TIM_IO_CHECK_COLLECTIVE OR CMAKE_BUILD_TYPE STREQUAL "Debug")
  tim_add_abort_test(collective_skip
    EXPECT "sync_file: compute rank 0 waited .* s for the other compute ranks")
  tim_add_abort_test(collective_different
    EXPECT "_file: compute rank [01] is in this call, but another compute rank")
  tim_add_abort_test(collective_region_type
    EXPECT "read_region: compute rank [01] is in this call, but another compute rank")
endif()

# MPI_Finalize while an I/O system is alive.
tim_add_abort_test(finalize_with_live_io_system PROGRAM test_tim_iosystem_abort
  EXPECT "MPI_Finalize was called while 1 I/O system\\(s\\) still alive")
