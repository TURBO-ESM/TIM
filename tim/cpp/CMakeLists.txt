# TIM's C++ infrastructure layer (namespace TIM)
#
# Built two ways:
#   - As part of the full TIM build, via the top-level CMakeLists.txt
#   - Or, standalone by C++ consumers (e.g. protoMOMxx):
#     add_subdirectory() or `cmake -S tim/cpp`
#
# Targets:
#   TIM::tim_base  abort, Time, Stagger. MPI only; never links AMReX or PIO.
#   TIM::tim_io    the I/O layer: tim_base + PIO. Never links AMReX. Only when
#                  TIM_ENABLE_IO is on. Debug builds, and TIM_IO_CHECK_COLLECTIVE=ON,
#                  add a check that every compute rank makes each collective call.
#   TIM::tim       the AMReX core (Runtime, Domain, checksums). Links tim_base
#                  only, so a consumer of tim alone carries no PIO requirement.

cmake_minimum_required(VERSION 3.24)
project(TIM_cpp LANGUAGES C CXX)

# ON for full TIM builds and the test suite (both set it before add_subdirectory)
# and for direct configures of this directory; OFF by default when a consumer
# embeds this directory, so embedding tim alone never resolves or fetches PIO.
option(TIM_ENABLE_IO "Build the AMReX-free I/O targets (requires PIO)" ${PROJECT_IS_TOP_LEVEL})
option(TIM_FETCH_DEPS "Fetch missing dependencies (GoogleTest, PIO)" ON)
option(TIM_IO_CHECK_COLLECTIVE
       "Check that every compute rank makes each collective I/O call (always on in Debug builds)" OFF)

if(NOT TARGET MPI::MPI_CXX)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()
if(NOT TARGET AMReX::amrex)
  # An AMReX built with AMReX_FORTRAN=ON requires the importing project to enable Fortran
  include(CheckLanguage)
  check_language(Fortran)
  if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
  endif()
  find_package(AMReX REQUIRED)
endif()

# Position the C++ runtime last on consumers' link lines: tim's object files and
# AMReX::amrex reference it (e.g. __cxa_call_terminate), and GNU ld with
# --as-needed (default on some Linux distros, incl. NCAR Derecho) drops it if it
# comes before the archives that need it. Fortran-linked consumers rely on this.
#
# Which runtime depends on the platform as well as the compiler: clang (Apple's
# or upstream) defaults to libc++ on macOS only. On Linux it uses libstdc++,
# like GNU and IntelLLVM. A Linux clang told to use libc++ (-stdlib=libc++) would
# still get stdc++ here; no supported toolchain does that, so it isn't handled.
set(_tim_libcxx    "$<AND:$<CXX_COMPILER_ID:Clang,AppleClang>,$<PLATFORM_ID:Darwin>>")
set(_tim_libstdcxx "$<AND:$<CXX_COMPILER_ID:GNU,IntelLLVM,Clang>,$<NOT:${_tim_libcxx}>>")
set(_tim_cxx_runtime
    $<${_tim_libstdcxx}:stdc++>
    $<${_tim_libcxx}:c++>)

# --- tim_base ------------------------------------------------------------------
add_library(tim_base STATIC
    core/tim_abort.cpp
    core/tim_time.cpp
)
add_library(TIM::tim_base ALIAS tim_base)

target_include_directories(tim_base PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include/tim>)
target_link_libraries(tim_base PUBLIC MPI::MPI_CXX ${_tim_cxx_runtime})
target_compile_features(tim_base PUBLIC cxx_std_20)
set_target_properties(tim_base PROPERTIES CXX_EXTENSIONS OFF)

# --- tim_io --------------------------------------------------------------------
if(TIM_ENABLE_IO)
  # find_package(PIO) or FetchContent pio2_6_8 -> PIO::PIO_C
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindOrFetchPIO.cmake)

  add_library(tim_io STATIC
      io/tim_pio.cpp
      io/tim_pio_broadcast.cpp
      io/tim_pio_errors.cpp
      io/tim_io_decomp.cpp
  )
  add_library(TIM::tim_io ALIAS tim_io)

  # tim_base supplies MPI, the include path and the C++20 requirement. PIO is
  # private, so a consumer of tim_io cannot include pio.h by accident; the
  # static library still puts it on consumers' link lines.
  target_link_libraries(tim_io
      PUBLIC tim_base
      PRIVATE PIO::PIO_C
      PUBLIC ${_tim_cxx_runtime})
  target_compile_definitions(tim_io PRIVATE
      $<$<OR:$<CONFIG:Debug>,$<BOOL:${TIM_IO_CHECK_COLLECTIVE}>>:TIM_IO_CHECK_COLLECTIVE>)
  set_target_properties(tim_io PROPERTIES CXX_EXTENSIONS OFF)
endif()

# --- tim -----------------------------------------------------------------------
add_library(tim STATIC
    core/tim_domain.cpp
    core/tim_runtime.cpp
    tim_coms_infra.cpp
    tim_coms_infra_C_API.cpp
    tim_profile.cpp
)
add_library(TIM::tim ALIAS tim)

# An AMReX built with a GPU backend expands AMREX_GPU_HOST_DEVICE and friends
# (AMReX_GpuQualifiers.H) to literal __host__ __device__ tokens unconditionally,
# which only a CUDA-aware compiler understands. Any TU including AMReX headers
# must then itself be compiled as CUDA. AMReX_CUDA_FOUND is baked into
# AMReXConfig.cmake at AMReX's own install time, so this has no effect -- and
# adds no CUDA Toolkit requirement -- for a CPU-only AMReX.
if(AMReX_CUDA_FOUND)
  enable_language(CUDA)
  include(AMReXTargetHelpers)
  setup_target_for_cuda_compilation(tim)
endif()

# tim_base supplies MPI, the include path and the C++20 requirement.
target_link_libraries(tim PUBLIC tim_base AMReX::amrex ${_tim_cxx_runtime})
set_target_properties(tim PROPERTIES CXX_EXTENSIONS OFF)

# --- layering ------------------------------------------------------------------
# Enforce the layering in the target table above: fail the configure if a TIM
# target directly links a layer it must not. Checking each TIM target's own links
# covers the chain, since tim_io reaches AMReX only through tim_base or PIO.
# Deferred to the end of this directory so links added later still count.
function(tim_assert_no_direct_link target regex)
  get_target_property(deps ${target} INTERFACE_LINK_LIBRARIES)
  if(deps MATCHES "${regex}")
    message(FATAL_ERROR "${target} must not link ${CMAKE_MATCH_0} (links: ${deps})")
  endif()
endfunction()

cmake_language(DEFER CALL tim_assert_no_direct_link tim_base "AMReX::|libamrex|PIO::|libpioc")
cmake_language(DEFER CALL tim_assert_no_direct_link tim "PIO::|libpioc")
if(TIM_ENABLE_IO)
  cmake_language(DEFER CALL tim_assert_no_direct_link tim_io "AMReX::|libamrex")
endif()

# Install/export rules: ON for full TIM builds (the top level sets
# TIM_CPP_INSTALL before add_subdirectory) and for direct configures of
# this directory; OFF by default when a consumer embeds this directory
option(TIM_CPP_INSTALL "Install the tim library and its headers" ${PROJECT_IS_TOP_LEVEL})
if(TIM_CPP_INSTALL)
  set(_tim_install_targets tim_base tim)
  if(TIM_ENABLE_IO)
    list(APPEND _tim_install_targets tim_io)
  endif()
  install(TARGETS ${_tim_install_targets}
    EXPORT TIMExports
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib)
  # turbotmp_bridge_c_types.h is included by tim_coms_infra_C_API.h, so it
  # installs alongside it -- consumers of an installed TIM::tim need both.
  install(FILES
      tim_coms_infra.hpp
      tim_coms_infra_C_API.h
      tim_profile.hpp
      turbotmp_bridge_c_types.h
      DESTINATION include/tim)
  install(FILES
      core/tim_abort.hpp
      core/tim_domain.hpp
      core/tim_runtime.hpp
      core/tim_stagger.hpp
      core/tim_time.hpp
      DESTINATION include/tim/core)
  if(TIM_ENABLE_IO)
    install(FILES
        io/tim_pio.hpp
        io/tim_io_decomp.hpp
        DESTINATION include/tim/io)
  endif()
endif()
