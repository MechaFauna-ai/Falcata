cmake_minimum_required(VERSION 3.28)

option(USE_MPI "Enable MPI-based distributed learning" OFF)
option(USE_OPENMP "Enable OpenMP" ON)
option(USE_SWIG "Enable SWIG to generate Java API" OFF)
option(USE_TIMETAG "Set to ON to output time costs" OFF)
option(USE_CUDA "Enable CUDA-accelerated training " OFF)
# NCCL is never linked: types come from the vendored header
# (external_libs/nccl) and libnccl.so.2 is dlopen'ed on first multi-GPU use
# (src/cuda/nccl_shim.cpp), so enabling this costs nothing at build or install
# time. OFF only on Windows, where NCCL has no official distribution. The CUDA
# driver library gets the same treatment (src/cuda/cuda_driver_shim.cpp), so a
# CUDA build imports on a machine without the NVIDIA driver and trains on the
# CPU there.
if(WIN32)
    option(USE_NCCL "Enable NCCL for multi-GPU CUDA training (requires USE_CUDA)" OFF)
else()
    option(USE_NCCL "Enable NCCL for multi-GPU CUDA training (requires USE_CUDA)" ON)
endif()
option(USE_DEBUG "Set to ON for Debug mode" OFF)
option(USE_SANITIZER "Use sanitizer flags" OFF)
# Applies to GNU/Clang and nvcc. Never applied to the R-package build: CRAN
# rejects -Werror, and R's own headers warn under -Wextra.
option(USE_WERROR "Treat compiler warnings as errors" ON)
set(
  ENABLED_SANITIZERS
  "address" "leak" "undefined"
  CACHE
  STRING
  "Semicolon separated list of sanitizer names, e.g., 'address;leak'. \
Supported sanitizers are address, leak, undefined and thread."
)
option(USE_HOMEBREW_FALLBACK "(macOS-only) also look in 'brew --prefix' for libraries (e.g. OpenMP)" ON)
option(BUILD_CLI "Build the 'falcata' command-line interface in addition to lib_falcata" ON)
option(BUILD_CPP_TEST "Build C++ tests with Google Test" OFF)
option(BUILD_STATIC_LIB "Build static library" OFF)
option(INSTALL_HEADERS "Install headers to CMAKE_INSTALL_PREFIX (e.g. '/usr/local/include')" ON)
option(__BUILD_FOR_PYTHON "Set to ON if building lib_falcata for use with the Python-package" OFF)
option(__BUILD_FOR_R "Set to ON if building lib_falcata for use with the R-package" OFF)
# The Python- and R-package builds configure a fresh temporary directory each time,
# so a cache would never be hit there.
if(__BUILD_FOR_PYTHON OR __BUILD_FOR_R)
  set(FLC_USE_CCACHE_DEFAULT OFF)
else()
  set(FLC_USE_CCACHE_DEFAULT ON)
endif()
option(USE_CCACHE "Compile through ccache (4.8 or newer) when it is found" ${FLC_USE_CCACHE_DEFAULT})
if(__BUILD_FOR_R)
  set(FLC_USE_PCH_DEFAULT OFF)
else()
  set(FLC_USE_PCH_DEFAULT ON)
endif()
option(USE_PCH "Use precompiled headers for C++ test targets" ${FLC_USE_PCH_DEFAULT})
# Off by default: the PCH is force-included by absolute build-dir path, so sccache
# cannot share library objects across build directories or worktrees when it is on.
option(USE_PCH_LIB "Also use precompiled headers for the library objects (falcata_objs)" OFF)

# If using Visual Studio generators, always target v10.x of the Windows SDK.
# Doing this avoids lookups that could fall back to very old versions, e.g. by finding
# outdated registry entries.
# ref: https://cmake.org/cmake/help/latest/variable/CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION.html
if(CMAKE_GENERATOR MATCHES "Visual Studio")
    set(CMAKE_SYSTEM_VERSION 10.0 CACHE INTERNAL "target Windows SDK version" FORCE)
endif()

project(falcata LANGUAGES C CXX)

if(APPLE)
  # CMAKE_OSX_ARCHITECTURES, when set, overrides the host architecture (cross and universal builds)
  if(CMAKE_OSX_ARCHITECTURES)
    set(FLC_APPLE_ARCHS "${CMAKE_OSX_ARCHITECTURES}")
  else()
    set(FLC_APPLE_ARCHS "${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  if(FLC_APPLE_ARCHS MATCHES "x86_64|i386")
    message(
      FATAL_ERROR
      "Intel Macs are not supported: Falcata on macOS requires Apple Silicon (M1 or newer), "
      "but this build targets '${FLC_APPLE_ARCHS}'. On an Apple Silicon Mac, this means CMake or "
      "Python is running under Rosetta: use arm64 versions of them."
    )
  endif()
endif()

if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    set(FLC_USE_METAL_DEFAULT ON)
else()
    set(FLC_USE_METAL_DEFAULT OFF)
endif()
option(USE_METAL "Enable Apple Silicon Metal backend" ${FLC_USE_METAL_DEFAULT})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")

#-- ccache
if(USE_CCACHE AND NOT MSVC)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    execute_process(
      COMMAND "${CCACHE_PROGRAM}" --version
      OUTPUT_VARIABLE FLC_CCACHE_VERSION_OUTPUT
      ERROR_QUIET
    )
    string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" FLC_CCACHE_VERSION "${FLC_CCACHE_VERSION_OUTPUT}")
    if(FLC_CCACHE_VERSION VERSION_LESS 4.8)
      message(STATUS "Not using ccache ${FLC_CCACHE_VERSION} (${CCACHE_PROGRAM}): 4.8 or newer is required")
    else()
      # nvcc folds the working directory into internal symbol names, which ccache does not
      # hash without -g; a per-build-directory namespace keeps cached CUDA objects
      # byte-identical. C and C++ objects do not embed the build directory (and ccache
      # hashes cwd automatically under -g), so passing base_dir lets them share cache
      # entries across build directories even when referencing generated build headers.
      foreach(lang C CXX CUDA)
        # CUDA is enabled after this point, so CMake has not yet applied its environment launcher.
        if(NOT DEFINED CMAKE_${lang}_COMPILER_LAUNCHER AND NOT DEFINED ENV{CMAKE_${lang}_COMPILER_LAUNCHER})
          if(lang STREQUAL "CUDA")
            set(CMAKE_${lang}_COMPILER_LAUNCHER "${CCACHE_PROGRAM};namespace=${CMAKE_BINARY_DIR}")
          else()
            set(CMAKE_${lang}_COMPILER_LAUNCHER "${CCACHE_PROGRAM};base_dir=${CMAKE_BINARY_DIR}")
          endif()
        endif()
      endforeach()
      message(STATUS "Using ccache ${FLC_CCACHE_VERSION}: ${CCACHE_PROGRAM}")
    endif()
  endif()
endif()

#-- Sanitizer
if(USE_SANITIZER)
  if(MSVC)
    message(FATAL_ERROR "Sanitizers are not supported with MSVC.")
  endif()
  include(cmake/Sanitizer.cmake)
  enable_sanitizers("${ENABLED_SANITIZERS}")
endif()

if(__BUILD_FOR_PYTHON OR __BUILD_FOR_R OR USE_SWIG)
    # the SWIG wrapper, the Python and R packages don't require the CLI
    set(BUILD_CLI OFF)
    # installing the SWIG wrapper, the R and Python packages shouldn't place LightGBM's headers
    # outside of where the package is installed
    set(INSTALL_HEADERS OFF)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "4.8.2")
    message(FATAL_ERROR "Insufficient gcc version (${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "3.8")
    message(FATAL_ERROR "Insufficient Clang version (${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "8.1.0")
    message(FATAL_ERROR "Insufficient AppleClang version (${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(MSVC)
  if(MSVC_VERSION LESS 1900)
    message(FATAL_ERROR "Insufficient MSVC version (${MSVC_VERSION})")
  endif()
endif()

if(USE_SWIG)
  find_package(SWIG REQUIRED)
  find_package(Java REQUIRED)
  find_package(JNI REQUIRED)
  include(UseJava)
  include(UseSWIG)
  set(SWIG_CXX_EXTENSION "cxx")
  set(SWIG_EXTRA_LIBRARIES "")
  set(SWIG_JAVA_EXTRA_FILE_EXTENSIONS ".java" "JNI.java")
  set(SWIG_MODULE_JAVA_LANGUAGE "JAVA")
  set(SWIG_MODULE_JAVA_SWIG_LANGUAGE_FLAG "java")
  set(CMAKE_SWIG_OUTDIR "${CMAKE_CURRENT_BINARY_DIR}/java")
  include_directories(Java_INCLUDE_DIRS)
  include_directories(JNI_INCLUDE_DIRS)
  include_directories($ENV{JAVA_HOME}/include)
  if(WIN32)
      set(FLC_SWIG_DESTINATION_DIR "${CMAKE_CURRENT_BINARY_DIR}/ai/falcata/windows/x86_64")
      include_directories($ENV{JAVA_HOME}/include/win32)
  elseif(APPLE)
      set(FLC_SWIG_DESTINATION_DIR "${CMAKE_CURRENT_BINARY_DIR}/ai/falcata/osx/aarch64")
      include_directories($ENV{JAVA_HOME}/include/darwin)
  else()
      set(FLC_SWIG_DESTINATION_DIR "${CMAKE_CURRENT_BINARY_DIR}/ai/falcata/linux/x86_64")
      include_directories($ENV{JAVA_HOME}/include/linux)
  endif()
  file(MAKE_DIRECTORY "${FLC_SWIG_DESTINATION_DIR}")
endif()

if(BUILD_CPP_TEST AND MSVC)
  # Use /MT flag to statically link the C runtime so all targets share the
  # same runtime as the test executable.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if(__BUILD_FOR_R)
    find_package(LibR REQUIRED)
    message(STATUS "LIBR_EXECUTABLE: ${LIBR_EXECUTABLE}")
    message(STATUS "LIBR_INCLUDE_DIRS: ${LIBR_INCLUDE_DIRS}")
    message(STATUS "LIBR_LIBS_DIR: ${LIBR_LIBS_DIR}")
    message(STATUS "LIBR_CORE_LIBRARY: ${LIBR_CORE_LIBRARY}")
    include_directories(${LIBR_INCLUDE_DIRS})
    add_definitions(-DLGB_R_BUILD)
endif()

if(USE_TIMETAG)
    add_definitions(-DTIMETAG)
endif()

if(USE_DEBUG)
    add_definitions(-DDEBUG)
endif()

if(USE_MPI)
    find_package(MPI REQUIRED)
    add_definitions(-DUSE_MPI)
else()
    add_definitions(-DUSE_SOCKET)
endif()

# The Python build turns USE_CUDA on by default, which is right everywhere CUDA
# can exist. Apple dropped CUDA support entirely, so honouring it there only
# produces a confusing configure failure -- fall back to the CPU build instead.
if(USE_CUDA AND APPLE)
    message(STATUS "USE_CUDA=ON ignored on macOS (no CUDA toolkit exists for it): building CPU-only.")
    set(USE_CUDA OFF CACHE BOOL "Enable CUDA-accelerated training " FORCE)
endif()

if(USE_CUDA)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    # The first enable_language(CUDA) caches nvcc's default target as
    # CMAKE_CUDA_ARCHITECTURES when the user gave none. Keep that default only as
    # a normal variable (try_compile needs one) and an empty cache entry, so a
    # later -DCMAKE_CUDA_ARCHITECTURES is recognised as the user's choice even when
    # it equals the default. Build dirs configured before FALCATA_CUDA_ARCHS_TRACKED
    # existed hold that default ("52" or "75") in the cache.
    file(GLOB _falcata_cuda_determined "${CMAKE_BINARY_DIR}/CMakeFiles/*/CMakeCUDACompiler.cmake")
    if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(_falcata_cuda_archs_injected TRUE)
    elseif(NOT DEFINED CACHE{FALCATA_CUDA_ARCHS_TRACKED} AND _falcata_cuda_determined
            AND CMAKE_CUDA_ARCHITECTURES MATCHES "^(52|75)$")
        set(_falcata_cuda_archs_injected TRUE)
    endif()
    enable_language(CUDA)
    if(_falcata_cuda_archs_injected)
        set(FALCATA_USER_CUDA_ARCHS "")
        if(NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
            set(FALCATA_CUDA_DEFAULT_ARCHS "${CMAKE_CUDA_ARCHITECTURES}" CACHE INTERNAL "")
        endif()
        set(CMAKE_CUDA_ARCHITECTURES "" CACHE STRING "CUDA architectures" FORCE)
        set(CMAKE_CUDA_ARCHITECTURES "${FALCATA_CUDA_DEFAULT_ARCHS}")
    else()
        set(FALCATA_USER_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    set(FALCATA_CUDA_ARCHS_TRACKED ON CACHE INTERNAL "")
    set(USE_OPENMP ON CACHE BOOL "CUDA requires OpenMP" FORCE)
endif()

if(USE_OPENMP)
    if(APPLE)
        find_package(OpenMP)
        if(NOT OpenMP_FOUND)
            if(USE_HOMEBREW_FALLBACK)
                # libomp 15.0+ from brew is keg-only, so have to search in other locations.
                # See https://github.com/Homebrew/homebrew-core/issues/112107#issuecomment-1278042927.
                execute_process(COMMAND brew --prefix libomp
                            OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
                            OUTPUT_STRIP_TRAILING_WHITESPACE)
                set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include")
                set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include")
                set(OpenMP_C_LIB_NAMES omp)
                set(OpenMP_CXX_LIB_NAMES omp)
                set(OpenMP_omp_LIBRARY ${HOMEBREW_LIBOMP_PREFIX}/lib/libomp.dylib)
            endif()
            find_package(OpenMP REQUIRED)
        endif()
    else()
        find_package(OpenMP REQUIRED)
    endif()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

if(USE_CUDA)
    find_package(CUDAToolkit 11.0 REQUIRED)
    include(cmake/CheckCudaToolkitVersion.cmake)
    set(_falcata_nvcc_out "")
    set(_falcata_nvcc_rc 1)
    set(_falcata_live_nvcc_version "")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        set(_falcata_nvcc "${CMAKE_CUDA_COMPILER}")
        if(NOT _falcata_nvcc)
            set(_falcata_nvcc "nvcc")
        endif()
        execute_process(
            COMMAND ${_falcata_nvcc} --version
            OUTPUT_VARIABLE _falcata_nvcc_out
            RESULT_VARIABLE _falcata_nvcc_rc
            ERROR_QUIET
        )
        if(_falcata_nvcc_rc EQUAL 0)
            falcata_parse_nvcc_version("${_falcata_nvcc_out}" _falcata_live_nvcc_version)
        endif()
    endif()
    falcata_validate_cuda_versions(
        "${CUDAToolkit_VERSION}"
        "${CMAKE_CUDA_COMPILER_ID}"
        "${CMAKE_CUDA_COMPILER_VERSION}"
        "${_falcata_live_nvcc_version}"
    )
    if(USE_NCCL)
        # nothing to find or link: vendored header for types, dlopen at runtime
        include_directories("${PROJECT_SOURCE_DIR}/external_libs/nccl")
    else()
        message(STATUS "USE_NCCL is OFF: building single-GPU only, without the NCCL dependency.")
    endif()
    include_directories(${CUDAToolkit_INCLUDE_DIRS})
    # These are forwarded (-Xcompiler=) to nvcc's host compiler. -fPIC and -Wall
    # are GCC/Clang spellings; MSVC (the CUDA host compiler on Windows) rejects
    # them (-fPIC is also meaningless there), so skip them under MSVC. The OpenMP
    # flag is valid for both host compilers.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=${OpenMP_CXX_FLAGS}")
    if(NOT MSVC)
        # -ffp-contract=off: host code in .cu files follows the CPU build (see CMAKE_CXX_FLAGS below)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-fPIC -Xcompiler=-Wall -Xcompiler=-ffp-contract=off")
    endif()
    # Warnings-as-errors gate our own sources on GCC/Clang. It is skipped under
    # MSVC -- matching the CPU build, which never adds /WX -- both for the host
    # -Xcompiler=-Werror and for nvcc's own device-side "-Werror all-warnings":
    # on Windows, nvcc has surfaced device-side diagnostics from third-party
    # headers that Linux's toolchain does not, and those are not our code.
    # Device code is identical across platforms and is already gated by the
    # Linux CUDA CI.
    if(USE_WERROR AND NOT __BUILD_FOR_R AND NOT MSVC)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Werror")
        # nvcc's own device-side diagnostics (e.g. cross-execution-space-call) are
        # separate from the host compiler's; "all-warnings" landed in CUDA 11.2.
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.2")
            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Werror all-warnings")
        else()
            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Werror cross-execution-space-call")
        endif()
    endif()

    # If the user passed -DCMAKE_CUDA_ARCHITECTURES (e.g. "120-real" for fast
    # local builds on a single GPU), honor it verbatim. Otherwise build for
    # every architecture the detected toolkit supports.
    # reference for mapping of CUDA toolkit component versions to supported architectures ("compute capabilities"):
    # https://en.wikipedia.org/wiki/CUDA#GPUs_supported
    # CUDA 13.0 removed offline-compilation support for Maxwell (sm_50/52/53), Pascal (sm_60/61/62)
    # and Volta (sm_70/72). sm_75 (Turing) is the lowest still-supported architecture.
    # Detect the GPUs actually present so a plain `pip install falcata` builds
    # only for them (minutes instead of the better part of an hour). The
    # every-supported-arch build below remains the fallback when no GPU is
    # visible at build time (docker build stages, CPU-only CI).
    set(FALCATA_DETECTED_ARCHS "")
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _falcata_caps
        RESULT_VARIABLE _falcata_caps_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_falcata_caps_rc EQUAL 0 AND NOT "${_falcata_caps}" STREQUAL "")
        string(REPLACE "\n" ";" _falcata_cap_list "${_falcata_caps}")
        foreach(_cap IN LISTS _falcata_cap_list)
            string(STRIP "${_cap}" _cap)
            string(REPLACE "." "" _cap "${_cap}")
            if(_cap MATCHES "^[0-9]+$")
                list(APPEND FALCATA_DETECTED_ARCHS "${_cap}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES FALCATA_DETECTED_ARCHS)
        list(SORT FALCATA_DETECTED_ARCHS COMPARE NATURAL)
    endif()

    # The toolkit bounds what is compilable: CUDA 13 removed offline
    # compilation for everything below sm_75, so a detected Pascal/Volta GPU
    # must fail here with the remedy, not minutes later inside nvcc.
    if(NOT "${FALCATA_DETECTED_ARCHS}" STREQUAL "")
        if(_falcata_nvcc_rc EQUAL 0 AND _falcata_nvcc_out MATCHES "release ([0-9]+)\\.")
            set(_falcata_nvcc_major "${CMAKE_MATCH_1}")
            if(_falcata_nvcc_major GREATER_EQUAL 13)
                set(_falcata_supported "")
                set(_falcata_dropped "")
                foreach(_arch IN LISTS FALCATA_DETECTED_ARCHS)
                    if(_arch LESS 75)
                        list(APPEND _falcata_dropped "sm_${_arch}")
                    else()
                        list(APPEND _falcata_supported "${_arch}")
                    endif()
                endforeach()
                if(NOT "${_falcata_dropped}" STREQUAL "")
                    message(
                        WARNING
                        "CUDA ${_falcata_nvcc_major} cannot compile for detected GPU(s) ${_falcata_dropped}: "
                        "CUDA 13 removed support for architectures below sm_75. "
                        "Building for these GPUs needs a CUDA 12.x toolkit."
                    )
                endif()
                if("${_falcata_supported}" STREQUAL "")
                    message(
                        FATAL_ERROR
                        "None of the detected GPU(s) can be targeted by this CUDA toolkit. "
                        "Install a CUDA 12.x toolkit (e.g. 12.9) and rebuild, "
                        "or pass -DCMAKE_CUDA_ARCHITECTURES to target a different device."
                    )
                endif()
                set(FALCATA_DETECTED_ARCHS ${_falcata_supported})
            endif()
        endif()
    endif()

    if(NOT "${FALCATA_USER_CUDA_ARCHS}" STREQUAL "")
        set(CUDA_ARCHS "${FALCATA_USER_CUDA_ARCHS}")
    elseif(NOT "${FALCATA_DETECTED_ARCHS}" STREQUAL "")
        # real code for each detected GPU + PTX of the newest for forward compat
        set(CUDA_ARCHS ${FALCATA_DETECTED_ARCHS})
        list(GET CUDA_ARCHS -1 _falcata_max_arch)
        list(TRANSFORM CUDA_ARCHS APPEND "-real")
        list(APPEND CUDA_ARCHS "${_falcata_max_arch}-virtual")
        message(STATUS "Building for the detected GPU(s): ${FALCATA_DETECTED_ARCHS}")
        message(STATUS "  (pass -DCMAKE_CUDA_ARCHITECTURES=... to override)")
    else()
        message(STATUS "No GPU detected at build time; building for every architecture the toolkit supports")
        if(CUDAToolkit_VERSION VERSION_LESS "13.0")
            set(CUDA_ARCHS "60" "61")
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
                # sm_62 is Tegra X2 (ARM64-only); skip on x86_64 builds.
                list(APPEND CUDA_ARCHS "62")
            endif()
            list(APPEND CUDA_ARCHS "70" "75")
        else()
            set(CUDA_ARCHS "75")
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.0")
            list(APPEND CUDA_ARCHS "80")
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.1")
            list(APPEND CUDA_ARCHS "86")
        endif()
        if(
            CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.5"
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
        )
            # sm_87 is Jetson Orin (ARM64-only); skip on x86_64 builds.
            list(APPEND CUDA_ARCHS "87")
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.8")
            list(APPEND CUDA_ARCHS "89")
            list(APPEND CUDA_ARCHS "90")
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            list(APPEND CUDA_ARCHS "100")
        endif()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            # sm_110 is Jetson Thor (ARM64-only). It needs its own code: neither the cubins of another major
            # version nor the compute_120 PTX below run on it. Ask nvcc, since toolkits before it lack the target.
            execute_process(
                COMMAND ${CMAKE_CUDA_COMPILER} --list-gpu-code
                RESULT_VARIABLE _falcata_gpu_codes_rc
                OUTPUT_VARIABLE _falcata_gpu_codes
                ERROR_QUIET
            )
            if(NOT _falcata_gpu_codes_rc EQUAL 0)
                message(
                    WARNING
                    "${CMAKE_CUDA_COMPILER} --list-gpu-code exited with ${_falcata_gpu_codes_rc}; "
                    "cannot probe sm_110 (Jetson Thor) support"
                )
            elseif(_falcata_gpu_codes MATCHES "(^|[ \t\r\n])sm_110([ \t\r\n]|$)")
                list(APPEND CUDA_ARCHS "110")
            endif()
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            list(APPEND CUDA_ARCHS "120")
        endif()
        # Generate PTX for the most recent architecture for forwards compatibility
        list(POP_BACK CUDA_ARCHS CUDA_LAST_SUPPORTED_ARCH)
        list(TRANSFORM CUDA_ARCHS APPEND "-real")
        # Emit compute_110 PTX alongside sm_110 SASS so sm_11x Tegra derivatives can JIT
        # (compute_120 PTX cannot JIT onto sm_11x). If 110 were the last arch, it was popped
        # above and gets -real/-virtual below without duplication.
        list(FIND CUDA_ARCHS "110-real" _sm110_idx)
        if(_sm110_idx GREATER_EQUAL 0)
            math(EXPR _sm110_ptx_idx "${_sm110_idx} + 1")
            list(INSERT CUDA_ARCHS ${_sm110_ptx_idx} "110-virtual")
        endif()
        list(APPEND CUDA_ARCHS "${CUDA_LAST_SUPPORTED_ARCH}-real" "${CUDA_LAST_SUPPORTED_ARCH}-virtual")
    endif()
    message(STATUS "CUDA_ARCHITECTURES: ${CUDA_ARCHS}")
    # __CUDA_ARCH_LIST__ lists real (SASS) and virtual (PTX) targets alike, so
    # tell the runtime device check which is which: it warns when a device
    # runs this build through PTX JIT. X-macro lists (FALCATA_CUDA_ARCH(n)...)
    # because nvcc splits -D values on commas. Left undefined for "native",
    # "all" and "all-major", which CMake expands itself.
    set(FALCATA_CUDA_SASS_ARCH_LIST "")
    set(FALCATA_CUDA_PTX_ARCH_LIST "")
    set(_falcata_arch_kinds_known ON)
    foreach(_arch IN LISTS CUDA_ARCHS)
        if(_arch MATCHES "^([0-9]+)[af]?(-real|-virtual)?$")
            if(NOT "${CMAKE_MATCH_2}" STREQUAL "-virtual")
                string(APPEND FALCATA_CUDA_SASS_ARCH_LIST "FALCATA_CUDA_ARCH(${CMAKE_MATCH_1}0)")
            endif()
            if(NOT "${CMAKE_MATCH_2}" STREQUAL "-real")
                string(APPEND FALCATA_CUDA_PTX_ARCH_LIST "FALCATA_CUDA_ARCH(${CMAKE_MATCH_1}0)")
            endif()
        else()
            set(_falcata_arch_kinds_known OFF)
        endif()
    endforeach()
    # profiler source-line mapping in every kernel; costs real binary size,
    # so release wheels turn it off
    option(FALCATA_CUDA_LINEINFO "Embed CUDA -lineinfo" ON)
    if(USE_DEBUG)
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g")
    elseif(FALCATA_CUDA_LINEINFO)
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
    else()
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
    endif()
    # nvcc compresses only PTX in the fatbin by default and stores every cubin
    # raw. Compressing the cubins too (decompressed by the driver when a module
    # loads) makes a multi-architecture library several times smaller; release
    # wheels use "size". Empty, the default, keeps nvcc's behaviour.
    set(
      FALCATA_CUDA_FATBIN_COMPRESSION
      ""
      CACHE STRING
      "Compress all fatbin device code with this nvcc --compress-mode (size, balance, speed, default; CUDA 12.8+)"
    )
    if(NOT "${FALCATA_CUDA_FATBIN_COMPRESSION}" STREQUAL "")
      if(NOT FALCATA_CUDA_FATBIN_COMPRESSION MATCHES "^(size|balance|speed|default)$")
        message(
          FATAL_ERROR
          "FALCATA_CUDA_FATBIN_COMPRESSION must be size, balance, speed or default, "
          "got '${FALCATA_CUDA_FATBIN_COMPRESSION}'"
        )
      endif()
      if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR CUDAToolkit_VERSION VERSION_LESS "12.8")
        message(
          FATAL_ERROR
          "FALCATA_CUDA_FATBIN_COMPRESSION needs nvcc --compress-mode (CUDA 12.8+); "
          "this compiler is ${CMAKE_CUDA_COMPILER_ID} ${CUDAToolkit_VERSION}"
        )
      endif()
      set(
        CMAKE_CUDA_FLAGS
        "${CMAKE_CUDA_FLAGS} -Xfatbin=-compress-all --compress-mode=${FALCATA_CUDA_FATBIN_COMPRESSION}"
      )
    endif()
    # Parallelize per-architecture cicc/ptxas invocations inside nvcc (CUDA 11.2+).
    # Ignored by nvcc on single-architecture builds; bounded to 4 by default to
    # avoid memory oversubscription when paired with parallel Ninja/Make builds.
    set(
      FALCATA_NVCC_THREADS
      "4"
      CACHE STRING
      "Max nvcc --threads for multi-architecture CUDA builds (0 = all CPUs, 1 = disabled)"
    )
    if(
      CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
      AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.2"
      AND FALCATA_NVCC_THREADS MATCHES "^[0-9]+$"
      AND NOT "${FALCATA_NVCC_THREADS}" STREQUAL "1"
      AND NOT CMAKE_CUDA_FLAGS MATCHES "(^| )(--threads|-t)(=| |$)"
    )
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads=${FALCATA_NVCC_THREADS}")
    endif()
    # Optional cicc multi-threaded optimization within each CUDA TU (CUDA 12.8+).
    # Off by default (1) because CUDA 13.2 cicc can emit malformed PTX under
    # --split-compile on translation units with very high kernel counts (observed
    # on cuda_data_partition.cu); pass -DFALCATA_NVCC_SPLIT_COMPILE=4 to opt in.
    # Note: thread count multiplies with FALCATA_NVCC_THREADS and parallel Ninja/Make jobs.
    set(
      FALCATA_NVCC_SPLIT_COMPILE
      "1"
      CACHE STRING
      "Max nvcc --split-compile threads per CUDA TU (CUDA 12.8+; 1 = disabled, 0 = all CPUs; multiplies with -j)"
    )
    if(NOT FALCATA_NVCC_SPLIT_COMPILE MATCHES "^[0-9]+$")
      message(
        WARNING
        "Ignoring invalid FALCATA_NVCC_SPLIT_COMPILE='${FALCATA_NVCC_SPLIT_COMPILE}' (expected non-negative integer)"
      )
    elseif(
      CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
      AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8"
      AND NOT "${FALCATA_NVCC_SPLIT_COMPILE}" STREQUAL "1"
      AND NOT CMAKE_CUDA_FLAGS MATCHES "(^| )--split-compile(=| |$)"
    )
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --split-compile=${FALCATA_NVCC_SPLIT_COMPILE}")
    endif()
    message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")

    add_definitions(-DUSE_CUDA)
    if(USE_NCCL)
        add_definitions(-DUSE_NCCL)
    endif()

    if(NOT DEFINED CMAKE_CUDA_STANDARD)
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()
endif()

if(USE_METAL)
    if(NOT APPLE)
      message(FATAL_ERROR "USE_METAL=ON is only supported on Apple/macOS.")
    endif()
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(FATAL_ERROR "USE_METAL=ON requires AppleClang/Clang (Objective-C++ ARC); got ${CMAKE_CXX_COMPILER_ID}.")
    endif()
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    add_definitions(-DUSE_METAL)
endif()

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#include <xmmintrin.h>
int main() {
  int a = 0;
  _mm_prefetch(&a, _MM_HINT_NTA);
  return 0;
}
" MM_PREFETCH)

if(${MM_PREFETCH})
  message(STATUS "Using _mm_prefetch")
  add_definitions(-DMM_PREFETCH)
endif()

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#include <mm_malloc.h>
int main() {
  char *a = (char*)_mm_malloc(8, 16);
  _mm_free(a);
  return 0;
}
" MM_MALLOC)

if(${MM_MALLOC})
  message(STATUS "Using _mm_malloc")
  add_definitions(-DMM_MALLOC)
endif()

if(UNIX OR MINGW OR CYGWIN)
  set(
    CMAKE_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} -pthread -Wextra -Wall -Wno-ignored-attributes -Wno-unknown-pragmas -Wno-return-type"
  )
  # No fused multiply-add unless the source asks for one. GCC and Clang otherwise contract a * b + c into an
  # FMA whenever the target has it, so the same data trained to different models (and parsed to different
  # doubles) depending on whether the compiler's default ISA includes FMA: ubuntu-latest's GCC 15 does and
  # its GCC 13 did not. MSVC does not contract by default.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off")
  if(MINGW)
    # ignore this warning: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=95353
    set(
      CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -Wno-stringop-overflow"
    )
  endif()
  if(USE_DEBUG)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
  else()
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Default ON for local/CI developer builds; OFF for packaged release builds
    # (Python wheels, R packages, SWIG jars) so release artifacts do not vary by host linker.
    if(__BUILD_FOR_PYTHON OR __BUILD_FOR_R OR USE_SWIG)
      set(FLC_USE_FAST_LINKER_DEFAULT OFF)
    else()
      set(FLC_USE_FAST_LINKER_DEFAULT ON)
    endif()
    option(
      FALCATA_USE_FAST_LINKER
      "Use the mold or lld linker when available on Linux"
      ${FLC_USE_FAST_LINKER_DEFAULT}
    )
    if(
      FALCATA_USE_FAST_LINKER
      AND NOT CMAKE_LINKER_TYPE
      AND NOT CMAKE_CXX_FLAGS MATCHES "-fuse-ld="
      AND NOT CMAKE_EXE_LINKER_FLAGS MATCHES "-fuse-ld="
      AND NOT CMAKE_SHARED_LINKER_FLAGS MATCHES "-fuse-ld="
      AND NOT CMAKE_MODULE_LINKER_FLAGS MATCHES "-fuse-ld="
    )
      include(CheckLinkerFlag)
      # gold is not a candidate: binutils deprecated it in 2.44 and no longer maintains it.
      # lld cannot link GCC's LTO IR objects; skip it when GCC LTO is active.
      set(_flc_ld_candidates mold lld)
      if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(CMAKE_INTERPROCEDURAL_OPTIMIZATION OR CMAKE_CXX_FLAGS MATCHES "(^| )-flto(=| |$)")
          set(_flc_ld_candidates mold)
        endif()
      endif()
      foreach(_flc_ld IN LISTS _flc_ld_candidates)
        string(TOUPPER "${_flc_ld}" _flc_ld_upper)
        check_linker_flag(CXX "-fuse-ld=${_flc_ld}" FALCATA_HAS_LD_${_flc_ld_upper})
        if(FALCATA_HAS_LD_${_flc_ld_upper})
          set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fuse-ld=${_flc_ld}")
          set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fuse-ld=${_flc_ld}")
          set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} -fuse-ld=${_flc_ld}")
          message(STATUS "Using fast linker: ${_flc_ld}")
          break()
        endif()
      endforeach()
    endif()
    if(USE_DEBUG)
      # Opt-in because .dwo files remain in the build directory (not installed alongside binaries).
      option(FALCATA_SPLIT_DWARF "Use -gsplit-dwarf for faster Debug links on Linux (dev builds)" OFF)
      if(FALCATA_SPLIT_DWARF)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-gsplit-dwarf" FALCATA_HAS_SPLIT_DWARF)
        if(FALCATA_HAS_SPLIT_DWARF)
          set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -gsplit-dwarf")
        endif()
      endif()
    endif()
  endif()
  if(USE_SWIG)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-strict-aliasing")
  endif()
  if(NOT USE_OPENMP)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-private-field")
  endif()
  if(__BUILD_FOR_R AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-cast-function-type")
  endif()
  if(USE_WERROR AND NOT __BUILD_FOR_R)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
  if(USE_METAL)
    set(
      CMAKE_OBJCXX_FLAGS
      "${CMAKE_OBJCXX_FLAGS} -fobjc-arc -pthread -Wextra -Wall -Wno-ignored-attributes"
    )
    set(
      CMAKE_OBJCXX_FLAGS
      "${CMAKE_OBJCXX_FLAGS} -Wno-unknown-pragmas -Wno-return-type -ffp-contract=off"
    )
    if(USE_DEBUG)
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -g -O0")
    else()
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -O3 -funroll-loops")
    endif()
    if(NOT BUILD_STATIC_LIB)
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fPIC")
    endif()
    if(USE_OPENMP)
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    else()
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-private-field")
    endif()
    if(USE_WERROR AND NOT __BUILD_FOR_R)
      set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -Werror")
    endif()
  endif()
endif()

if(WIN32 AND MINGW)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -static-libstdc++")
endif()

# Check if inet_pton is already available, to avoid conflicts with the implementation in LightGBM.
# As of 2022, MinGW started including a definition of inet_pton.
if(WIN32)
  include(CheckSymbolExists)
  list(APPEND CMAKE_REQUIRED_LIBRARIES "ws2_32")
  check_symbol_exists(inet_pton "ws2tcpip.h" WIN_INET_PTON_FOUND)
  if(WIN_INET_PTON_FOUND)
    add_definitions(-DWIN_HAS_INET_PTON)
  endif()
  list(REMOVE_ITEM CMAKE_REQUIRED_LIBRARIES "ws2_32")
endif()

if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 /MP /utf-8")
    if(USE_CUDA)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/utf-8")
    endif()
    if(__BUILD_FOR_R)
        # MSVC does not like this commit:
        # https://github.com/wch/r-source/commit/fb52ac1a610571fcb8ac92d886b9fefcffaa7d48
        #
        # and raises "error C3646: 'private_data_c': unknown override specifier"
        add_definitions(-DR_LEGACY_RCOMPLEX)
    endif()
    if(USE_DEBUG)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Od")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /Ob2 /Oi /Ot /Oy")
    endif()
else()
    if(NOT BUILD_STATIC_LIB)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC")
    endif()
    if(NOT USE_DEBUG)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -funroll-loops")
    endif()
endif()

set(Falcata_HEADER_DIR ${PROJECT_SOURCE_DIR}/include)

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR})
set(LIBRARY_OUTPUT_PATH ${PROJECT_SOURCE_DIR})

include_directories(${Falcata_HEADER_DIR})

if(USE_MPI)
  include_directories(${MPI_CXX_INCLUDE_PATH})
endif()

# Order the heaviest CPU TUs first so Ninja launches them at t=0 instead of
# stranding them at the tail of parallel builds.
set(
    FLC_SOURCES
      src/treelearner/serial_tree_learner.cpp
      src/io/dataset.cpp
      src/metric/metric.cpp
      src/treelearner/feature_histogram_numerical.cpp
      src/treelearner/serial_vector_leaf_oblivious.cpp
      src/io/tree.cpp
      src/objective/objective_function.cpp
      src/io/dataset_loader.cpp
      src/boosting/gbdt_prediction.cpp
      src/io/multi_val_sparse_bin.cpp
      src/treelearner/feature_histogram.cpp
      src/boosting/boosting.cpp
      src/boosting/composite_boosting.cpp
      src/boosting/ensemble_l2_stacker.cpp
      src/boosting/gbdt_model_binary.cpp
      src/boosting/gbdt_model_export.cpp
      src/boosting/gbdt_model_import.cpp
      src/boosting/gbdt_model_text.cpp
      src/boosting/feature_neutral.cpp
      src/boosting/gbdt.cpp
      src/boosting/prediction_early_stop.cpp
      src/boosting/sample_strategy.cpp
      src/boosting/ensemble_imbalance.cpp
      src/boosting/diverse_ensemble_planner.cpp
      src/boosting/ebm.cpp
      src/io/bin.cpp
      src/io/cat_ctr_transform.cpp
      src/io/datetime_parser.cpp
      src/io/feature_pool_transform.cpp
      src/io/sparse_svd.cpp
      src/io/neural_tabular.cpp
      src/isolation/isolation_forest.cpp
      src/fit_many/fit_many.cpp
      src/fit_many/fit_many_irf.cpp
      src/many_target/many_target.cpp
      src/causal/causal_forest.cpp
      src/survival/survival_forest.cpp
      src/ranger/geurts_forest.cpp
      src/ranger/ranger_forest.cpp
      src/ranger/ranger_serialize.cpp
      src/catset/catset_forest.cpp
      src/boosting/hurdle_reconcile.cpp
      src/conformal/conformal.cpp
      src/evaluation/group_bootstrap.cpp
      src/io/config_auto.cpp
      src/io/config.cpp
      src/io/bio_packed_io.cpp
      src/io/dense_bin.cpp
      src/io/file_io.cpp
      src/io/json11.cpp
      src/io/metadata.cpp
      src/io/multi_val_dense_bin.cpp
      src/io/parser.cpp
      src/io/sparse_bin.cpp
      src/io/tomek_links.cpp
      src/io/worker_sample_check.cpp
      src/io/train_share_states.cpp
      src/io/zlib_codec.cpp
      src/metric/dcg_calculator.cpp
      src/network/linker_topo.cpp
      src/network/linkers_mpi.cpp
      src/network/linkers_socket.cpp
      src/network/network.cpp
      src/treelearner/data_parallel_tree_learner.cpp
      src/treelearner/feature_parallel_tree_learner.cpp
      src/treelearner/gradient_discretizer.cpp
      src/treelearner/linear_leaf_solver.cpp
      src/treelearner/linear_tree_learner.cpp
      src/treelearner/piecewise_linear_tree.cpp
      src/treelearner/tree_learner.cpp
      src/treelearner/voting_parallel_tree_learner.cpp
      src/utils/common.cpp
      src/utils/falcata_plan.cpp
      src/utils/openmp_wrapper.cpp
      src/compressor/add.cpp
      src/compressor/born_again.cpp
      src/compressor/compilers.cpp
      src/compressor/inspect.cpp
      src/compressor/lossless_encoding.cpp
      src/compressor/quickscorer.cpp
      src/fpga/fpga_ir.cpp
      src/fpga/fpga_export.cpp
)
set(
    FLC_CUDA_SOURCES
      src/boosting/cuda/cuda_score_updater.cpp
      src/boosting/cuda/cuda_bagging.cu
      src/boosting/cuda/cuda_row_mult.cu
      src/boosting/cuda/cuda_dart.cu
      src/boosting/cuda/cuda_oob_loss.cu
      src/boosting/cuda/cuda_score_updater.cu
      src/boosting/cuda/cuda_feature_neutral.cu
      src/boosting/cuda/cuda_ensemble_aggregate.cu
      src/boosting/cuda/cuda_ensemble_group_blend.cu
      src/boosting/cuda/cuda_ensemble_multiclass.cu
      src/boosting/cuda/cuda_ensemble_selector.cu
      src/boosting/cuda/cuda_predictor.cpp
      src/boosting/cuda/cuda_predictor.cu
      src/boosting/cuda/cuda_predictor_leaf.cu
      src/boosting/cuda/cuda_predictor_pgbm.cu
      src/boosting/cuda/cuda_predictor_sparse.cu
      src/boosting/cuda/cuda_hurdle_reconcile.cu
      src/boosting/cuda/cuda_ibug.cu
      src/boosting/cuda/cuda_ebm.cu
      src/boosting/cuda/cuda_predictor_contrib_float.cu
      src/boosting/cuda/cuda_predictor_contrib_double.cu
      src/boosting/cuda/cuda_predictor_pdp.cu
      src/boosting/cuda/cuda_predictor_raw_float.cu
      src/boosting/cuda/cuda_predictor_raw_double.cu
      src/boosting/cuda/cuda_predictor_early_stop_float.cu
      src/boosting/cuda/cuda_predictor_early_stop_float_cat.cu
      src/boosting/cuda/cuda_predictor_early_stop_double.cu
      src/boosting/cuda/cuda_predictor_early_stop_double_cat.cu
      src/boosting/cuda/cuda_predictor_vector_float.cu
      src/boosting/cuda/cuda_predictor_vector_float_cat.cu
      src/boosting/cuda/cuda_predictor_vector_double.cu
      src/boosting/cuda/cuda_predictor_vector_double_cat.cu
      src/boosting/cuda/cuda_predictor_pairwise_float.cu
      src/boosting/cuda/cuda_predictor_pairwise_float_cat.cu
      src/boosting/cuda/cuda_predictor_pairwise_double.cu
      src/boosting/cuda/cuda_predictor_pairwise_double_cat.cu
      src/boosting/cuda/cuda_predictor_pairwise_jobs_float.cu
      src/boosting/cuda/cuda_predictor_pairwise_jobs_double.cu
      src/metric/cuda/cuda_binary_metric.cpp
      src/metric/cuda/cuda_multiclass_metric.cpp
      src/metric/cuda/cuda_pointwise_metric.cpp
      src/metric/cuda/cuda_regression_metric.cpp
      src/metric/cuda/cuda_multiclass_metric.cu
      src/metric/cuda/cuda_multi_quantile_metric.cu
      src/metric/cuda/cuda_ordinal_cdf_metric.cu
      src/metric/cuda/cuda_pointwise_metric.cu
      src/metric/cuda/cuda_rank_metric.cu
      src/metric/cuda/cuda_ranking_binary_metric.cu
      src/metric/cuda/cuda_xentropy_metric.cu
      src/metric/cuda/cuda_distributional_metric.cu
      src/metric/cuda/cuda_rmse_with_uncertainty_metric.cu
      src/metric/cuda/cuda_survival_metric.cu
      src/metric/cuda/cuda_fairness_metric.cu
      src/metric/cuda/cuda_era_metric.cu
      src/metric/cuda/cuda_pearson_metric.cu
      src/objective/cuda/cuda_binary_objective.cpp
      src/objective/cuda/cuda_era_objective.cpp
      src/objective/cuda/cuda_fairgbm_objective.cpp
      src/objective/cuda/cuda_multiclass_objective.cpp
      src/objective/cuda/cuda_multi_quantile_objective.cpp
      src/objective/cuda/cuda_rank_objective.cpp
      src/objective/cuda/cuda_regression_objective.cpp
      src/objective/cuda/cuda_distributional_objective.cpp
      src/objective/cuda/cuda_rmse_with_uncertainty_objective.cpp
      src/objective/cuda/cuda_survival_objective.cpp
      src/objective/cuda/cuda_binary_objective.cu
      src/objective/cuda/cuda_era_objective.cu
      src/objective/cuda/cuda_label_mask.cu
      src/objective/cuda/cuda_fairgbm_objective.cu
      src/objective/cuda/cuda_multiclass_objective.cu
      src/objective/cuda/cuda_multiclass_objective_registers.cu
      src/objective/cuda/cuda_multiclass_objective_lean_unweighted.cu
      src/objective/cuda/cuda_multiclass_objective_lean_weighted.cu
      src/objective/cuda/cuda_multi_quantile_objective.cu
      src/objective/cuda/cuda_ordinal_cdf_objective.cu
      src/objective/cuda/cuda_nccl_quantile_renew.cu
      src/objective/cuda/cuda_rank_objective.cu
      src/objective/cuda/cuda_regression_objective.cu
      src/objective/cuda/cuda_distributional_objective.cu
      src/objective/cuda/cuda_rmse_with_uncertainty_objective.cu
      src/objective/cuda/cuda_survival_objective.cu
      src/treelearner/cuda/cuda_best_split_finder.cpp
      src/treelearner/cuda/cuda_data_partition.cpp
      src/treelearner/cuda/cuda_ensemble_trainer.cpp
      src/treelearner/cuda/cuda_ensemble_trainer.cu
      src/treelearner/cuda/cuda_forest_trainer.cpp
      src/treelearner/cuda/cuda_small_tree_batch_grower.cu
      src/treelearner/cuda/cuda_multiclass_trainer.cpp
      src/treelearner/cuda/cuda_histogram_constructor.cpp
      src/treelearner/cuda/cuda_leaf_splits.cpp
      src/treelearner/cuda/cuda_oblivious_tree.cu
      src/treelearner/cuda/cuda_oblivious_vector_tree.cu
      src/treelearner/cuda/cuda_sparse_oblique.cu
      src/treelearner/cuda/cuda_era_tree.cu
      src/treelearner/cuda/cuda_piecewise_linear_tree.cu
      src/treelearner/cuda/cuda_pgbm_leaf_var.cu
      src/treelearner/cuda/cuda_single_gpu_tree_learner.cpp
      src/treelearner/cuda/cuda_best_split_finder_vector.cu
      src/treelearner/cuda/cuda_best_split_finder_vector_reg.cu
      src/treelearner/cuda/cuda_best_split_finder_warp_fp64.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_fast_nonquant_fp64.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_special_nonquant_fp64.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_fast_nonquant_fp32.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_special_nonquant_fp32.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_fast_discretized.cu
      src/treelearner/cuda/cuda_best_split_finder_leaf_special_discretized.cu
      src/treelearner/cuda/cuda_best_split_finder_level_fast.cu
      src/treelearner/cuda/cuda_best_split_finder_level_reg.cu
      src/treelearner/cuda/cuda_best_split_finder_level_nonquant.cu
      src/treelearner/cuda/cuda_data_partition.cu
      src/treelearner/cuda/cuda_honest_tree.cu
      src/treelearner/cuda/cuda_gradient_discretizer.cu
      src/treelearner/cuda/cuda_histogram_constructor.cu
      src/treelearner/cuda/cuda_subbyte_hist.cu
      src/treelearner/cuda/cuda_histogram_constructor_pair_joint.cu
      src/treelearner/cuda/cuda_histogram_constructor_pair_joint_code5.cu
      src/treelearner/cuda/cuda_histogram_constructor_pair_joint_code5_dl.cu
      src/treelearner/cuda/cuda_histogram_constructor_bin8.cu
      src/treelearner/cuda/cuda_histogram_constructor_bin8_quant.cu
      src/treelearner/cuda/cuda_histogram_constructor_bin16.cu
      src/treelearner/cuda/cuda_histogram_constructor_bin32.cu
      src/treelearner/cuda/cuda_histogram_constructor_vector.cu
      src/treelearner/cuda/cuda_best_split_finder.cu
      src/treelearner/cuda/cuda_best_split_finder_warp_fp32.cu
      src/treelearner/cuda/cuda_device_levels.cu
      src/treelearner/cuda/cuda_selective_r3.cu
      src/treelearner/cuda/cuda_leaf_splits.cu
      src/treelearner/cuda/cuda_linear_gram_ozaki2.cu
      src/treelearner/cuda/cuda_single_gpu_tree_learner.cu
      src/treelearner/cuda/cuda_tomek_links.cu
      src/io/cuda/cuda_cat_ctr_transform.cu
      src/io/cuda/cuda_cat_ctr_fit.cu
      src/io/cuda/cuda_feature_pool_transform.cu
      src/io/cuda/cuda_feature_pool_fit.cu
      src/io/cuda/cuda_neural_tabular.cu
      src/isolation/cuda/cuda_isolation_forest.cu
      src/fit_many/cuda/cuda_fit_many.cu
      src/many_target/cuda/cuda_many_target.cu
      src/evaluation/cuda/cuda_group_bootstrap.cu
      src/causal/cuda/cuda_causal_forest.cu
      src/survival/cuda/cuda_survival_forest.cu
      src/ranger/cuda/cuda_geurts_forest.cu
      src/ranger/cuda/cuda_ranger_device_ops.cu
      src/ranger/cuda/cuda_ranger_forest.cu
      src/treelearner/cuda/cuda_wide_tree_learner.cu
      src/catset/cuda/cuda_catset_forest.cu
      src/io/cuda/cuda_column_data.cu
      src/io/cuda/cuda_dense_binner.cu
      src/io/cuda/cuda_oblique_transform.cu
      src/io/cuda/cuda_tree.cu
      src/io/cuda/cuda_column_data.cpp
      src/io/cuda/cuda_dense_binner.cpp
      src/io/cuda/cuda_pool_transform.cpp
      src/io/cuda/cuda_metadata.cpp
      src/io/cuda/cuda_row_data.cpp
      src/io/cuda/cuda_tree.cpp
      src/cuda/cuda_utils.cpp
      src/cuda/cuda_driver_shim.cpp
      src/cuda/cuda_device_probe.cu
      src/cuda/cuda_algorithms.cu
      src/compressor/fil_cuda.cu
)

if(USE_NCCL)
  list(APPEND FLC_CUDA_SOURCES src/boosting/cuda/nccl_gbdt.cpp src/cuda/nccl_shim.cpp)
endif()

set(
    FLC_METAL_SOURCES
      src/metal/metal_context.mm
      src/metal/metal_kernel_profile.mm
      src/treelearner/metal/metal_advanced_modes.mm
      src/treelearner/metal/metal_leaf_ops.mm
      src/treelearner/metal/metal_tree_learner.mm
      src/treelearner/metal/metal_vector_tree_learner.mm
      src/treelearner/metal/metal_wide_tree_learner.mm
      src/treelearner/metal/metal_oblivious_tree.mm
      src/boosting/metal/metal_boosting_ops.mm
      src/boosting/metal/metal_predictor.mm
      src/boosting/metal/metal_predictor_pdp.mm
      src/boosting/metal/metal_vector_predictor.mm
      src/boosting/metal/metal_ensemble_aggregate.mm
      src/isolation/metal/metal_isolation_forest.mm
      src/ebm/metal/metal_ebm.mm
      src/survival/metal/metal_survival_forest.mm
      src/causal/metal/metal_causal_forest.mm
      src/catset/metal/metal_catset_forest.mm
      src/io/metal/metal_cat_ctr.mm
      src/io/metal/metal_feature_pool.mm
      src/io/metal/metal_oblique_transform.mm
      src/io/metal/metal_row_mult.mm
      src/io/metal/metal_tomek_links.mm
      src/io/metal/metal_neural_tabular.mm
      src/fit_many/metal/metal_fit_many.mm
      src/many_target/metal/metal_many_target.mm
      src/evaluation/metal/metal_group_bootstrap.mm
      src/ranger/metal/metal_geurts_forest.mm
      src/boosting/metal/metal_ibug.mm
      src/boosting/metal/metal_hurdle_reconcile.mm
      src/ranger/metal/metal_ranger_forest.mm
)

if(USE_METAL)
  list(APPEND FLC_SOURCES ${FLC_METAL_SOURCES})
endif()

if(USE_CUDA)
  # Schedule the longest CUDA device TUs before CXX sources so Ninja starts
  # them at t=0 alongside cmake_pch.hxx.gch instead of stranding them behind the
  # PCH-unblocked .cpp wave, followed by mid-heavy CUDA TUs and heavy CPU TUs,
  # while keeping lighter CUDA sources at the tail to backfill idle workers.
  string(
    CONCAT _flc_cuda_heavy_re
    "^src/("
    "boosting/cuda/cuda_predictor"
    "|objective/cuda/cuda_multiclass_objective"
    "|treelearner/cuda/(cuda_best_split_finder|cuda_histogram_constructor|cuda_data_partition)"
    ").*\\.cu$"
  )
  string(
    CONCAT _flc_cuda_mid_re
    "^src/("
    "(treelearner/cuda/(cuda_selective_r3|cuda_device_levels|cuda_single_gpu_tree_learner"
    "|cuda_gradient_discretizer|cuda_linear_gram_ozaki2|cuda_sparse_oblique"
    "|cuda_piecewise_linear_tree|cuda_oblivious_tree|cuda_oblivious_vector_tree|cuda_ensemble_trainer)"
    "|objective/cuda/(cuda_regression_objective|cuda_survival_objective)"
    "|metric/cuda/cuda_survival_metric"
    "|io/cuda/(cuda_tree|cuda_dense_binner|cuda_cat_ctr_fit|cuda_feature_pool_fit)"
    "|cuda/cuda_algorithms)\\.cu"
    "|treelearner/cuda/(cuda_single_gpu_tree_learner|cuda_ensemble_trainer)\\.cpp"
    ")$"
  )
  set(_flc_cuda_heavy_cu "")
  set(_flc_cuda_mid_cu "")
  set(_flc_cuda_rest "")
  foreach(_src IN LISTS FLC_CUDA_SOURCES)
    if(_src MATCHES "${_flc_cuda_heavy_re}")
      list(APPEND _flc_cuda_heavy_cu "${_src}")
    elseif(_src MATCHES "${_flc_cuda_mid_re}")
      list(APPEND _flc_cuda_mid_cu "${_src}")
    else()
      list(APPEND _flc_cuda_rest "${_src}")
    endif()
  endforeach()
  list(PREPEND FLC_SOURCES ${_flc_cuda_heavy_cu} ${_flc_cuda_mid_cu})
  list(APPEND FLC_SOURCES ${_flc_cuda_rest})
endif()

# Declare falcata_capi_objs before falcata_objs so Ninja schedules the heavy
# C API TUs at t=0 instead of starting them after the falcata_objs wave.
set(
  API_SOURCES
    src/c_api_dataset.cpp
    src/c_api_predict.cpp
    src/c_api_cat_ctr.cpp
    src/c_api_feature_pool.cpp
    src/c_api_isolation.cpp
    src/c_api_fit_many.cpp
    src/c_api_many_target.cpp
    src/c_api_cross_fit_teacher.cpp
    src/c_api_causal.cpp
    src/c_api_bio_io.cpp
    src/c_api_survival_forest.cpp
    src/c_api_ranger.cpp
    src/c_api_catset.cpp
    src/c_api_conformal.cpp
    src/c_api_hurdle.cpp
    src/c_api_evaluation.cpp
    src/c_api_ibug.cpp
    src/c_api_ebm.cpp
    src/c_api_fpga.cpp
    src/c_api_oblique.cpp
    src/c_api.cpp
    src/c_api_ensemble.cpp
    src/boosting/cross_fit_teacher.cpp
    src/boosting/ensemble_orchestrator.cpp
    src/boosting/ensemble_target_transform.cpp
    src/boosting/signed_magnitude.cpp
    src/c_api_ensemble_orchestrator.cpp
    src/c_api_ensemble_planner.cpp
    src/c_api_ensemble_select.cpp
    src/c_api_ensemble_pearson.cpp
    src/c_api_compressor.cpp
    src/compressor/auto_compressor.cpp
)
# Only build the R part of the library if building for
# use with the R-package
if(__BUILD_FOR_R)
  list(APPEND API_SOURCES "src/falcata_R.cpp")
endif()

add_library(falcata_capi_objs OBJECT ${API_SOURCES})

add_library(falcata_objs OBJECT ${FLC_SOURCES})
if(NOT __BUILD_FOR_R AND UNIX)
  target_link_libraries(falcata_objs PUBLIC ${CMAKE_DL_LIBS})
endif()

if(BUILD_CLI)
    add_executable(falcata src/main.cpp src/application/application.cpp)
    target_link_libraries(falcata PRIVATE falcata_objs)
endif()

if(BUILD_STATIC_LIB)
  add_library(_falcata STATIC)
else()
  add_library(_falcata SHARED)
endif()

# R expects libraries of the form <project>.{dll,dylib,so}, not lib_<project>.{dll,dylib,so}
if(__BUILD_FOR_R)
  set_target_properties(
    _falcata
    PROPERTIES
      PREFIX ""
      OUTPUT_NAME "falcata"
  )
endif()

# LightGBM headers include openmp, cuda, R etc. headers,
# thus PUBLIC is required for building _falcata_swig target.
target_link_libraries(_falcata PUBLIC falcata_capi_objs falcata_objs)

if(MSVC AND NOT __BUILD_FOR_R)
  set_target_properties(_falcata PROPERTIES OUTPUT_NAME "lib_falcata")
endif()

if(USE_SWIG)
  set_property(SOURCE swig/falcatalib.i PROPERTY CPLUSPLUS ON)
  list(APPEND swig_options -package ai.falcata)
  set_property(SOURCE swig/falcatalib.i PROPERTY SWIG_FLAGS "${swig_options}")
  swig_add_library(_falcata_swig LANGUAGE java SOURCES swig/falcatalib.i)
  swig_link_libraries(_falcata_swig _falcata)
  if(USE_WERROR AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    # The SWIG wrapper is GENERATED code: it legitimately wraps deprecated C API
    # entry points (the deprecation is aimed at end users, not the binding) and
    # inlines c_api.h helpers into JNI TUs where -Wformat-truncation fires.
    # Same spirit as the vendored SYSTEM includes: -Werror gates our sources,
    # not machine-produced ones.
    target_compile_options(_falcata_swig PRIVATE -Wno-error)
  endif()
  set_target_properties(
    _falcata_swig
    PROPERTIES
      # needed to ensure Linux build does not have lib prefix specified twice, e.g. liblib_falcata_swig
      PREFIX ""
      # needed in some versions of CMake for VS and MinGW builds to ensure output dll has lib prefix
      OUTPUT_NAME "lib_falcata_swig"
  )
  if(WIN32)
    set(FLC_SWIG_LIB_DESTINATION_PATH "${FLC_SWIG_DESTINATION_DIR}/lib_falcata_swig.dll")
    if(MINGW OR CYGWIN)
        set(FLC_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata.dll")
        set(FLC_SWIG_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata_swig.dll")
    else()
        set(FLC_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/Release/lib_falcata.dll")
        set(FLC_SWIG_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/Release/lib_falcata_swig.dll")
    endif()
  elseif(APPLE)
    set(FLC_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata.dylib")
    set(FLC_SWIG_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata_swig.jnilib")
    set(FLC_SWIG_LIB_DESTINATION_PATH "${FLC_SWIG_DESTINATION_DIR}/lib_falcata_swig.dylib")
  else()
    set(FLC_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata.so")
    set(FLC_SWIG_LIB_SOURCE_PATH "${PROJECT_SOURCE_DIR}/lib_falcata_swig.so")
    set(FLC_SWIG_LIB_DESTINATION_PATH "${FLC_SWIG_DESTINATION_DIR}/lib_falcata_swig.so")
  endif()
  add_custom_command(
      TARGET _falcata_swig
      POST_BUILD
      COMMAND "${Java_JAVAC_EXECUTABLE}" -d . java/*.java
      COMMAND
        "${CMAKE_COMMAND}"
        -E
        copy_if_different
        "${FLC_LIB_SOURCE_PATH}"
        "${FLC_SWIG_DESTINATION_DIR}"
      COMMAND
        "${CMAKE_COMMAND}"
        -E
        copy_if_different
        "${FLC_SWIG_LIB_SOURCE_PATH}"
        "${FLC_SWIG_LIB_DESTINATION_PATH}"
      COMMAND "${Java_JAR_EXECUTABLE}" -cf falcatalib.jar ai
    )
endif()

if(USE_MPI)
  target_link_libraries(falcata_objs PUBLIC ${MPI_CXX_LIBRARIES})
endif()

if(USE_OPENMP)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_libraries(falcata_objs PUBLIC OpenMP::OpenMP_CXX)
    # c_api headers also includes OpenMP headers, thus compiling
    # falcata_capi_objs needs include directory for OpenMP.
    # Specifying OpenMP in target_link_libraries will get include directory
    # requirements for compilation.
    # This uses CMake's Transitive Usage Requirements. Refer to CMake doc:
    # https://cmake.org/cmake/help/v3.16/manual/cmake-buildsystem.7.html#transitive-usage-requirements
    target_link_libraries(falcata_capi_objs PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

if(USE_CUDA)
  # The CUDA driver library (libcuda.so.1) is deliberately NOT linked: it
  # ships with the NVIDIA driver rather than the toolkit, so a wheel linked to
  # it cannot be imported on a machine without the driver. The driver check and
  # NCCL are dlopen'ed on first use instead (src/cuda/cuda_driver_shim.cpp,
  # src/cuda/nccl_shim.cpp), which is why the build needs neither a driver nor
  # the toolkit's link-time stub.
  target_link_libraries(falcata_objs PUBLIC ${CMAKE_DL_LIBS})
endif()

if(USE_METAL)
  target_link_libraries(falcata_objs PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(USE_CUDA)

  # Whole-program device compilation. No __device__ function or device global
  # crosses a translation unit here -- every shared device helper is defined in
  # a header -- so nothing needs relocatable device code. Separable compilation
  # would make each TU emit relocatable device code AND the device link emit the
  # final cubins, and the linked .so keeps both copies (__nv_relfatbin next to
  # .nv_fatbin), which roughly doubles a nine-architecture wheel.
  set_target_properties(
    falcata_objs
    PROPERTIES
      CUDA_ARCHITECTURES "${CUDA_ARCHS}"
      CUDA_SEPARABLE_COMPILATION OFF
  )
  if(_falcata_arch_kinds_known)
    set_property(
      SOURCE src/cuda/cuda_device_probe.cu
      APPEND PROPERTY COMPILE_DEFINITIONS
        "FALCATA_CUDA_SASS_ARCHS=${FALCATA_CUDA_SASS_ARCH_LIST}"
        "FALCATA_CUDA_PTX_ARCHS=${FALCATA_CUDA_PTX_ARCH_LIST}"
    )
  endif()

  set_target_properties(
    _falcata
    PROPERTIES
      CUDA_ARCHITECTURES "${CUDA_ARCHS}"
  )

  if(BUILD_CLI)
    set_target_properties(
      falcata
      PROPERTIES
        CUDA_ARCHITECTURES "${CUDA_ARCHS}"
    )
  endif()
endif()

if(WIN32)
    if(MINGW OR CYGWIN)
      target_link_libraries(falcata_objs PUBLIC ws2_32 iphlpapi)
    endif()
endif()

if(__BUILD_FOR_R)
  # utils/log.h and capi uses R headers, thus both object libraries need to link
  # with R lib.
  if(MSVC)
    set(R_LIB ${LIBR_MSVC_CORE_LIBRARY})
  else()
    set(R_LIB ${LIBR_CORE_LIBRARY})
  endif()
  target_link_libraries(falcata_objs PUBLIC ${R_LIB})
  target_link_libraries(falcata_capi_objs PUBLIC ${R_LIB})
endif()

function(falcata_enable_cxx_pch target)
  if(NOT USE_PCH OR __BUILD_FOR_R)
    return()
  endif()
  # Detect whether ccache (and not sccache) is the effective CXX launcher,
  # whether configured by CMake above or passed via CMAKE_CXX_COMPILER_LAUNCHER.
  set(_flc_pch_cxx_launcher "${CMAKE_CXX_COMPILER_LAUNCHER}")
  if(NOT _flc_pch_cxx_launcher AND DEFINED ENV{CMAKE_CXX_COMPILER_LAUNCHER})
    set(_flc_pch_cxx_launcher "$ENV{CMAKE_CXX_COMPILER_LAUNCHER}")
  endif()
  set(_flc_pch_launcher_exe "")
  if(_flc_pch_cxx_launcher)
    list(GET _flc_pch_cxx_launcher 0 _flc_pch_launcher_exe)
  endif()
  if(_flc_pch_launcher_exe MATCHES "(^|[/\\\\])ccache(\\.exe)?$")
    # KEY=VALUE launcher arguments require ccache 4.8+. Check the version of
    # the effective ccache executable (which may come from a user-supplied
    # CMAKE_CXX_COMPILER_LAUNCHER rather than the auto-detect block above).
    if(CCACHE_PROGRAM AND "${_flc_pch_launcher_exe}" STREQUAL "${CCACHE_PROGRAM}")
      set(_flc_pch_ccache_version "${FLC_CCACHE_VERSION}")
    else()
      execute_process(
        COMMAND "${_flc_pch_launcher_exe}" --version
        OUTPUT_VARIABLE _flc_pch_ccache_out
        ERROR_QUIET
      )
      string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _flc_pch_ccache_version "${_flc_pch_ccache_out}")
    endif()
    if(_flc_pch_ccache_version AND NOT _flc_pch_ccache_version VERSION_LESS 4.8)
      if(NOT "${_flc_pch_cxx_launcher}" MATCHES "sloppiness=")
        list(APPEND _flc_pch_cxx_launcher "sloppiness=pch_defines,time_macros")
      endif()
      set_target_properties(${target} PROPERTIES CXX_COMPILER_LAUNCHER "${_flc_pch_cxx_launcher}")
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fpch-preprocess>)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xclang -fno-pch-timestamp>")
    endif()
  endif()
  target_precompile_headers(${target} PRIVATE ${ARGN})
endfunction()

if(USE_PCH_LIB)
  falcata_enable_cxx_pch(
    falcata_objs
    <algorithm>
    <cmath>
    <cstdint>
    <cstring>
    <limits>
    <memory>
    <string>
    <unordered_map>
    <unordered_set>
    <utility>
    <vector>
    <Falcata/meta.h>
    <Falcata/utils/log.h>
    <Falcata/utils/openmp_wrapper.h>
    <Falcata/utils/common.h>
    <Falcata/utils/threading.h>
    <Falcata/utils/file_io.h>
    <Falcata/utils/random.h>
    <Falcata/config.h>
    <Falcata/bin.h>
  )
endif()

#-- Google C++ tests
if(BUILD_CPP_TEST)
  find_package(GTest CONFIG)
  if(NOT GTEST_FOUND)
    message(STATUS "Did not find Google Test in the system root. Fetching Google Test now...")
    include(FetchContent)
# lint_cmake: -readability/wonkycase
    fetchcontent_declare(
# lint_cmake: +readability/wonkycase
      googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG        v1.14.0
    )
# lint_cmake: -readability/wonkycase
    FetchContent_MakeAvailable(googletest)
# lint_cmake: +readability/wonkycase
    add_library(GTest::GTest ALIAS gtest)
  endif()

  set(Falcata_TEST_HEADER_DIR ${PROJECT_SOURCE_DIR}/tests/cpp_tests)
  include_directories(${Falcata_TEST_HEADER_DIR})

  set(
    CPP_TEST_SOURCES
      tests/cpp_tests/test_adapter_ips.cpp
      tests/cpp_tests/test_add_features_booster.cpp
      tests/cpp_tests/test_array_args.cpp
      tests/cpp_tests/test_arrow.cpp
      tests/cpp_tests/test_arrow_deprecated.cpp
      tests/cpp_tests/test_bin_mapper_serialize.cpp
      tests/cpp_tests/test_bio_packed_io.cpp
      tests/cpp_tests/test_binary_default_predicate.cpp
      tests/cpp_tests/test_binary_ranking_metrics_radix.cpp
      tests/cpp_tests/test_booster_clone.cpp
      tests/cpp_tests/test_rollback_to_iteration.cpp
      tests/cpp_tests/test_byte_buffer.cpp
      tests/cpp_tests/test_c_api_error.cpp
      tests/cpp_tests/test_reset_parameter_objectives.cpp
      tests/cpp_tests/test_chunked_array.cpp
      tests/cpp_tests/test_cli_custom_objective.cpp
      tests/cpp_tests/test_cli_linear_tree_predict.cpp
      tests/cpp_tests/test_linear_tree_reset_objective.cpp
      tests/cpp_tests/test_cli_ordinal_cdf_continuation.cpp
      tests/cpp_tests/test_cli_rf_multiclass_continuation.cpp
      tests/cpp_tests/test_cli_refit_feature_count.cpp
      tests/cpp_tests/test_cli_valid_header_order.cpp
      tests/cpp_tests/test_column_arrays.cpp
      tests/cpp_tests/test_colwise_iterators.cpp
      tests/cpp_tests/test_common.cpp
      tests/cpp_tests/test_compilers.cpp
      tests/cpp_tests/test_csc_row_iterator.cpp
      tests/cpp_tests/test_csr_csc_bounds_and_empty.cpp
      tests/cpp_tests/test_dataset_constructor_init.cpp
      tests/cpp_tests/test_dataset_share_states.cpp
      tests/cpp_tests/test_dataset_subset.cpp
      tests/cpp_tests/test_ensemble_aggregate.cpp
      tests/cpp_tests/test_dense_bin.cpp
      tests/cpp_tests/test_device_check_once.cpp
      tests/cpp_tests/test_arm64_simd_parity.cpp
      tests/cpp_tests/test_discretizer_zero_scale.cpp
      tests/cpp_tests/test_empty_binary_ranking_metrics.cpp
      tests/cpp_tests/test_exact_sum.cpp
      tests/cpp_tests/test_empty_global_leaf.cpp
      tests/cpp_tests/test_extreme_int_params.cpp
      tests/cpp_tests/test_strict_params.cpp
      tests/cpp_tests/test_falb_unaligned_view.cpp
      tests/cpp_tests/test_falb_writer_alignment.cpp
      tests/cpp_tests/test_fast_model_serialization.cpp
      tests/cpp_tests/test_find_groups.cpp
      tests/cpp_tests/test_fit_many_serialize.cpp
      tests/cpp_tests/test_fitmany_monotone_veccat_interconst.cpp
      tests/cpp_tests/test_flat_forest.cpp
      tests/cpp_tests/test_flat_forest_f32.cpp
      tests/cpp_tests/test_fpga_export.cpp
      tests/cpp_tests/test_geurts_feature_uniformity.cpp
      tests/cpp_tests/test_histogram_pool_move.cpp
      tests/cpp_tests/test_host_quantization.cpp
      tests/cpp_tests/test_if_else_linear_tree.cpp
      tests/cpp_tests/test_init_score_layout.cpp
      tests/cpp_tests/test_int_histogram.cpp
      tests/cpp_tests/test_lambdarank_ndcg_bit_parity.cpp
      tests/cpp_tests/test_leaf_splits.cpp
      tests/cpp_tests/test_linear_leaf_solver.cpp
      tests/cpp_tests/test_linear_prediction_extra_coefficients.cpp
      tests/cpp_tests/test_linear_tree_normal_eq.cpp
      tests/cpp_tests/test_distributed_linear_tree.cpp
      tests/cpp_tests/test_linkers.cpp
      tests/cpp_tests/test_linkers_sendrecv.cpp
      tests/cpp_tests/test_loaded_binary_objective.cpp
      tests/cpp_tests/test_loaded_tree_copy.cpp
      tests/cpp_tests/test_loaded_tree_dataset_score.cpp
      tests/cpp_tests/test_tree_add_prediction_score.cpp
      tests/cpp_tests/test_log.cpp
      tests/cpp_tests/test_main.cpp
      tests/cpp_tests/test_metal_context.cpp
      tests/cpp_tests/test_metric_score_transfer_scope.cpp
      tests/cpp_tests/test_model_importers.cpp
      tests/cpp_tests/test_multi_val_sparse_bin.cpp
      tests/cpp_tests/test_multi_val_sparse_bin_index.cpp
      tests/cpp_tests/test_multiclass_early_stop.cpp
      tests/cpp_tests/test_multiclass_softmax_tiling.cpp
      tests/cpp_tests/test_missing_label_mask.cpp
      tests/cpp_tests/test_monotone_constraints_missing.cpp
      tests/cpp_tests/test_nan_label_validation.cpp
      tests/cpp_tests/test_nccl_row_split.cpp
      tests/cpp_tests/test_ndcg_reinitialization.cpp
      tests/cpp_tests/test_nonquant_hist_cost.cpp
      tests/cpp_tests/test_cv_folds.cpp
      tests/cpp_tests/test_train_harness.cpp
      tests/cpp_tests/test_col_sampler.cpp
      tests/cpp_tests/test_colmajor_direct.cpp
      tests/cpp_tests/test_compact_fill.cpp
      tests/cpp_tests/test_cuda_device_tree.cpp
      tests/cpp_tests/test_cuda_categorical_record.cpp
      tests/cpp_tests/test_cuda_split_record_order.cpp
      tests/cpp_tests/test_cuda_ensemble_stream_order.cpp
      tests/cpp_tests/test_cuda_device_levels.cpp
      tests/cpp_tests/test_cuda_max_num_leaves.cpp
      tests/cpp_tests/test_cuda_selective_device_prefix.cpp
      tests/cpp_tests/test_cuda_device_tree_nonquant.cpp
      tests/cpp_tests/test_cuda_gradient_keys.cpp
      tests/cpp_tests/test_cuda_predictor.cpp
      tests/cpp_tests/test_oblique_transform.cpp
      tests/cpp_tests/test_oob_early_stopping.cpp
      tests/cpp_tests/test_embedded_oblique_booster.cpp
      tests/cpp_tests/test_ensemble_imbalance.cpp
      tests/cpp_tests/test_vector_leaf_cuda.cpp
      tests/cpp_tests/test_warp_find.cpp
      tests/cpp_tests/test_ensemble_l2_stacker.cpp
      tests/cpp_tests/test_ensemble_planner.cpp
      tests/cpp_tests/test_composite_boosting.cpp
      tests/cpp_tests/test_cuda_binary_vec_composite_fixes.cpp
      tests/cpp_tests/test_gbdt_rollback_empty_split_pathsmooth.cpp
      tests/cpp_tests/test_rf_refit_oblivious_pgbm_fixes.cpp
      tests/cpp_tests/test_refit_bagging_by_query.cpp
      tests/cpp_tests/test_four_minor_defects_1535.cpp
      tests/cpp_tests/test_security_deserialization.cpp
      tests/cpp_tests/test_ensemble_selector.cpp
      tests/cpp_tests/test_cross_fit_teacher.cpp
      tests/cpp_tests/test_ensemble_orchestrator.cpp
      tests/cpp_tests/test_ensemble_target_transform.cpp
      tests/cpp_tests/test_signed_magnitude.cpp
      tests/cpp_tests/test_cat_ctr_pool.cpp
      tests/cpp_tests/test_cuda_feature_pool_transform.cpp
      tests/cpp_tests/test_time_limit_clock.cpp
      tests/cpp_tests/test_vector_df_and_ensemble_cpu.cpp
      tests/cpp_tests/test_vector_leaf_histogram.cpp
      tests/cpp_tests/test_partition_leaf_predictions.cpp
      tests/cpp_tests/test_predict_batch_leaf_index.cpp
      tests/cpp_tests/test_predict_colmajor_arrow_batch.cpp
      tests/cpp_tests/test_predict_fast_csr_cols.cpp
      tests/cpp_tests/test_predict_mat_fast.cpp
      tests/cpp_tests/test_predict_auto_route.cpp
      tests/cpp_tests/test_openmp_thread_isolation.cpp
      tests/cpp_tests/test_predictor_threads.cpp
      tests/cpp_tests/test_quadrature_treeshap.cpp
      tests/cpp_tests/test_quantized_index.cpp
      tests/cpp_tests/test_random.cpp
      tests/cpp_tests/test_owned_model_dump.cpp
      tests/cpp_tests/test_save_binary_no_features.cpp
      tests/cpp_tests/test_serialize.cpp
      tests/cpp_tests/test_single_row.cpp
      tests/cpp_tests/test_small_node_search.cpp
      tests/cpp_tests/test_sparse_svd.cpp
      tests/cpp_tests/test_sparse_text_construct.cpp
      tests/cpp_tests/test_split_info.cpp
      tests/cpp_tests/test_split_thresholds.cpp
      tests/cpp_tests/test_stream.cpp
      tests/cpp_tests/test_swig_string_array.cpp
      tests/cpp_tests/test_tcp_socket.cpp
      tests/cpp_tests/test_text_reader.cpp
      tests/cpp_tests/test_conformal.cpp
      tests/cpp_tests/test_hurdle_reconcile.cpp
      tests/cpp_tests/test_group_bootstrap.cpp
      tests/cpp_tests/test_ibug.cpp
      tests/cpp_tests/test_ebm.cpp
      tests/cpp_tests/test_survival_forest.cpp
      tests/cpp_tests/test_catset_forest.cpp
      tests/cpp_tests/test_ranger_ignore_highcard.cpp
      tests/cpp_tests/test_cuda_oblivious_cegb.cpp
      tests/cpp_tests/test_oblivious_vector_cat_order.cpp
      tests/cpp_tests/test_model_export.cpp
      tests/cpp_tests/test_distributional_math.cpp
      tests/cpp_tests/test_threshold_dictionary_bounds.cpp
      tests/cpp_tests/test_trees_to_dataframe.cpp
      tests/cpp_tests/test_update_many_iters.cpp
      tests/cpp_tests/test_xentropy_lambda.cpp
      tests/cpp_tests/test_zlib_codec.cpp
      tests/cpp_tests/testutils.cpp
    )
  if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /permissive-")
  endif()
  # the CLI Application (src/main.cpp only adds main()), for tests of CLI tasks
  add_executable(testfalcata ${CPP_TEST_SOURCES} src/application/application.cpp)
  target_link_libraries(testfalcata PRIVATE falcata_objs falcata_capi_objs GTest::GTest)
  falcata_enable_cxx_pch(
    testfalcata
    <algorithm>
    <cmath>
    <cstdint>
    <cstring>
    <limits>
    <memory>
    <string>
    <unordered_map>
    <utility>
    <vector>
    <Falcata/meta.h>
    <Falcata/utils/log.h>
    <Falcata/utils/common.h>
    <gtest/gtest.h>
  )
  if(USE_CUDA)
    # Only tests that define/launch device code directly or include device-only headers remain .cu;
    # CUDA unit tests that only call library entry points compile as plain .cpp to avoid nvcc/fatbin overhead.
    target_sources(
      testfalcata
      PRIVATE
        tests/cpp_tests/test_cuda_algorithms.cu
        tests/cpp_tests/test_cuda_metadata.cpp
        tests/cpp_tests/test_cuda_metadata_kernel.cu
        tests/cpp_tests/test_cuda_copy_subrow.cpp
        tests/cpp_tests/test_cuda_device_level_budget.cpp
        tests/cpp_tests/test_cuda_ensemble_slot_budget.cpp
        tests/cpp_tests/test_cuda_ensemble_multigpu.cpp
        tests/cpp_tests/test_cuda_gradient_discretizer.cpp
        tests/cpp_tests/test_cuda_nccl_foundations.cpp
        tests/cpp_tests/test_cuda_metrics_all.cpp
        tests/cpp_tests/test_cuda_selective_r3.cpp
        tests/cpp_tests/test_cuda_lambdarank_cpu_parity.cpp
        tests/cpp_tests/test_cuda_multiclass_convert.cpp
        tests/cpp_tests/test_cuda_nonquant_fixed.cu
        tests/cpp_tests/test_cuda_block_count.cpp
        tests/cpp_tests/test_cuda_round_int.cu
        tests/cpp_tests/test_cuda_tree_from_host.cpp
        tests/cpp_tests/test_cuda_tree_score_node_table.cpp
        tests/cpp_tests/test_cuda_vector_capacity.cpp
        tests/cpp_tests/test_cuda_hist_slab_size.cpp
        tests/cpp_tests/test_cuda_host_histograms.cpp
        tests/cpp_tests/test_cuda_host_huge_pages.cpp
        tests/cpp_tests/test_cuda_learner_destructors.cpp
        tests/cpp_tests/test_cuda_precision_isolation.cpp
        tests/cpp_tests/test_cuda_concurrent_graph_capture.cpp
        tests/cpp_tests/test_cuda_multi_target_index.cpp
        tests/cpp_tests/test_cuda_regression_objectives_chunk256.cpp
        tests/cpp_tests/test_cuda_small_tree_batch.cpp
        tests/cpp_tests/test_cuda_random_advance.cpp
        tests/cpp_tests/test_cuda_rank_xendcg_query_bounds.cpp
        tests/cpp_tests/test_cuda_rank_xendcg_parity.cu
        tests/cpp_tests/test_cuda_query_softmax_yetirank.cpp
        tests/cpp_tests/test_cuda_binary_init_score.cpp
        tests/cpp_tests/test_cuda_row_data_partitions.cpp
        tests/cpp_tests/test_cuda_compact_fill_from_cols.cpp
        tests/cpp_tests/test_cuda_interleave_grad_hess.cpp
        tests/cpp_tests/test_cuda_split_packed_read8_cost.cpp
        tests/cpp_tests/test_cuda_bagging_parity.cpp
        tests/cpp_tests/test_cuda_wide_and_forest_empty_bag.cpp
        tests/cpp_tests/test_cuda_ensemble_aggregate.cpp
        tests/cpp_tests/test_cuda_ensemble_selector.cpp
        tests/cpp_tests/test_cuda_linear_gram_ozaki2.cu
        tests/cpp_tests/test_cuda_cat_ctr_transform.cpp
        tests/cpp_tests/test_cuda_oblique_transform.cpp
        tests/cpp_tests/test_cuda_shap_fold.cpp
        tests/cpp_tests/test_cuda_pack_radix32.cu
        tests/cpp_tests/test_cuda_pred_early_stop.cpp
        tests/cpp_tests/test_cuda_vector_leaf_sketchboost.cpp
        tests/cpp_tests/test_cuda_era_splitting.cpp
        tests/cpp_tests/test_cuda_nesterov.cpp
        tests/cpp_tests/test_cuda_fairgbm.cpp
        tests/cpp_tests/test_cuda_pgbm.cpp
        tests/cpp_tests/test_cuda_distributional.cpp
        tests/cpp_tests/test_cuda_hurdle_reconcile.cpp
        tests/cpp_tests/test_cuda_ibug.cpp
        tests/cpp_tests/test_cuda_ebm.cpp
        tests/cpp_tests/test_cuda_survival_forest.cpp
        tests/cpp_tests/test_cuda_oblique_adaptive_mhld.cpp
        tests/cpp_tests/test_cuda_catset_forest.cpp
        tests/cpp_tests/test_cuda_era_objectives.cpp
        tests/cpp_tests/test_cuda_goss_pl_era_oblique.cpp
        tests/cpp_tests/test_cuda_piecewise_linear_tree.cpp
        tests/cpp_tests/test_cuda_monotone_forced_cat.cpp
        tests/cpp_tests/test_cuda_rf_count_hist_invalidation.cpp
        tests/cpp_tests/test_cuda_iforest_catctr_fp.cpp
        tests/cpp_tests/test_cuda_ordinal_cdf.cpp
        tests/cpp_tests/test_cuda_predict_parity.cpp
        tests/cpp_tests/test_cuda_ranger_device_ops.cpp
    )
    set_target_properties(
      testfalcata
      PROPERTIES
        CUDA_ARCHITECTURES "${CUDA_ARCHS}"
    )
  endif()
  if(USE_METAL)
    target_sources(
      testfalcata
      PRIVATE
        tests/cpp_tests/test_metal_buffer_predict.mm
    )
    set_source_files_properties(
      tests/cpp_tests/test_metal_buffer_predict.mm
      PROPERTIES
        SKIP_PRECOMPILE_HEADERS ON
    )
  endif()
endif()

if(BUILD_CLI)
    install(
      TARGETS falcata
      RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
    )
endif()

if(__BUILD_FOR_PYTHON)
    # must match the Python package directory name (python-package/<name>)
    set(CMAKE_INSTALL_PREFIX "falcata")
endif()

# The macOS linker puts an absolute path to linked libraries in lib_falcata.dylib.
# This block overrides that information for LightGBM's OpenMP dependency, to allow
# finding that library in more places.
#
# This reduces the risk of runtime issues resulting from multiple {libgomp,libiomp,libomp}.dylib being loaded.
#
if(APPLE AND USE_OPENMP AND NOT BUILD_STATIC_LIB)
  # store path to {libgomp,libiomp,libomp}.dylib found at build time in a variable
  get_target_property(
    OpenMP_LIBRARY_LOCATION
    OpenMP::OpenMP_CXX
    INTERFACE_LINK_LIBRARIES
  )
  # get just the filename of that path
  # (to deal with the possibility that it might be 'libomp.dylib' or 'libgomp.dylib' or 'libiomp.dylib')
  get_filename_component(
    OpenMP_LIBRARY_NAME
    ${OpenMP_LIBRARY_LOCATION}
    NAME
  )
  # get directory of that path
  get_filename_component(
    OpenMP_LIBRARY_DIR
    ${OpenMP_LIBRARY_LOCATION}
    DIRECTORY
  )
  # get exact name of the library in a variable
  get_target_property(
    __LIB_FALCATA_OUTPUT_NAME
    _falcata
    OUTPUT_NAME
  )
  if(NOT __LIB_FALCATA_OUTPUT_NAME)
    set(__LIB_FALCATA_OUTPUT_NAME "lib_falcata")
  endif()

  if(CMAKE_SHARED_LIBRARY_SUFFIX_CXX)
    set(
      __LIB_FALCATA_FILENAME "${__LIB_FALCATA_OUTPUT_NAME}${CMAKE_SHARED_LIBRARY_SUFFIX_CXX}"
      CACHE INTERNAL "falcata shared library filename"
    )
  else()
    set(
      __LIB_FALCATA_FILENAME "${__LIB_FALCATA_OUTPUT_NAME}.dylib"
      CACHE INTERNAL "falcata shared library filename"
    )
  endif()

  # Override the absolute path to OpenMP with a relative one using @rpath.
  #
  # This also ensures that if a {libgomp,libiomp,libomp}.dylib has already been loaded, it'll just use that.
  add_custom_command(
    TARGET _falcata
    POST_BUILD
      COMMAND
        install_name_tool
        -change
        ${OpenMP_LIBRARY_LOCATION}
        "@rpath/${OpenMP_LIBRARY_NAME}"
        "${__LIB_FALCATA_FILENAME}"
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      COMMENT "Replacing hard-coded OpenMP install_name with '@rpath/${OpenMP_LIBRARY_NAME}'..."
  )
  # add RPATH entries to ensure the loader looks in the following, in the following order:
  #
  #   - (R-only) ${LIBR_LIBS_DIR}    (wherever R for macOS stores vendored third-party libraries)
  #   - ${OpenMP_LIBRARY_DIR}        (wherever find_package(OpenMP) found OpenMP at build time)
  #   - /opt/homebrew/opt/libomp/lib (where 'brew install' / 'brew link' puts libomp.dylib)
  #   - /opt/local/lib/libomp        (where 'port install' puts libomp.dylib)
  #

  # with some compilers, OpenMP ships with the compiler (e.g. libgomp with gcc)
  list(APPEND __omp_install_rpaths "${OpenMP_LIBRARY_DIR}")

  # with clang, libomp doesn't ship with the compiler and might be supplied separately
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(
        APPEND __omp_install_rpaths
          "/opt/homebrew/opt/libomp/lib"
          "/opt/local/lib/libomp"
      )
      # It appears that CRAN's macOS binaries compiled with -fopenmp have install names
      # of the form:
      #
      #   /Library/Frameworks/R.framework/Versions/4.3-arm64/Resources/lib/libomp.dylib
      #
      # That corresponds to the libomp.dylib that ships with the R framework for macOS, available
      # from https://cran.r-project.org/bin/macosx/.
      #
      # That absolute-path install name leads to that library being loaded unconditionally.
      #
      # That can result in e.g. 'library(data.table)' loading R's libomp.dylib and 'library(falcata)' loading
      # Homebrew's. Having 2 loaded in the same process can lead to segfaults and unpredictable behavior.
      #
      # This can't be easily avoided by forcing R-package builds in LightGBM to use R's libomp.dylib
      # at build time... LightGBM's CMake uses find_package(OpenMP), and R for macOS only provides the
      # library, not CMake config files for it.
      #
      # Best we can do, to allow CMake-based builds of the R-package here to continue to work
      # alongside CRAN-prepared binaries of other packages with OpenMP dependencies, is to
      # ensure that R's library directory is the first place the loader searches for
      # libomp.dylib when clang is used.
      #
      # ref: https://github.com/lightgbm-org/LightGBM/issues/6628
      #
      if(__BUILD_FOR_R)
        list(PREPEND __omp_install_rpaths "${LIBR_LIBS_DIR}")
      endif()
  endif()
  set_target_properties(
    _falcata
    PROPERTIES
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH "${__omp_install_rpaths}"
      INSTALL_RPATH_USE_LINK_PATH FALSE
  )
endif()

install(
  TARGETS _falcata
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
)

if(INSTALL_HEADERS)
    install(
      DIRECTORY ${Falcata_HEADER_DIR}/Falcata
      DESTINATION ${CMAKE_INSTALL_PREFIX}/include
    )
endif()
