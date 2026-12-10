if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message (FATAL_ERROR "The dual GPU backend launcher currently requires Linux.")
endif ()
if (PBRT_BUILD_BACKEND_MODULE)
  message (FATAL_ERROR "A backend module cannot itself contain a dual-backend launcher.")
endif ()
if (NOT EXISTS "${PBRT_OPTIX_PATH}/include/optix.h")
  message (FATAL_ERROR "PBRT_BUILD_DUAL_GPU_BACKENDS requires PBRT_OPTIX_PATH.")
endif ()

include (ExternalProject)
option (PBRT_DUAL_TEST_SYCL_GPU "Enable SYCL GPU integration tests" OFF)
set (PBRT_DUAL_BUILD_JOBS 8 CACHE STRING "Parallel compilation jobs per backend")
set (PBRT_DUAL_BACKEND_CMAKE_ARGS "" CACHE STRING "Additional CMake arguments for both backend builds")
set (PBRT_RGB_TO_SPECTRUM_TABLE_DIR "${CMAKE_CURRENT_BINARY_DIR}" CACHE PATH
     "Directory containing existing rgbspectrum_*.cpp files for pregenerated-table builds")
find_program (PBRT_DUAL_NVCC NAMES nvcc HINTS "${CUDA_TOOLKIT_ROOT_DIR}/bin"
              /usr/local/cuda/bin REQUIRED)
get_filename_component (PBRT_DUAL_CUDA_BIN "${PBRT_DUAL_NVCC}" DIRECTORY)
get_filename_component (PBRT_DUAL_CUDA_ROOT "${PBRT_DUAL_CUDA_BIN}" DIRECTORY)
set (PBRT_BACKEND_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/backends")

set (backend_args
  "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
  "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${PBRT_BACKEND_OUTPUT_DIR}"
  "-DCMAKE_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
  "-DCMAKE_MODULE_LINKER_FLAGS=${CMAKE_MODULE_LINKER_FLAGS}"
  "-DPBRT_BUILD_DUAL_GPU_BACKENDS=OFF"
  "-DPBRT_BUILD_BACKEND_MODULE=ON"
  "-DPBRT_BUILD_NATIVE_EXECUTABLE=${PBRT_BUILD_NATIVE_EXECUTABLE}"
  "-DPBRT_FLOAT_AS_DOUBLE=${PBRT_FLOAT_AS_DOUBLE}"
  "-DPBRT_DBG_LOGGING=${PBRT_DBG_LOGGING}"
  "-DPBRT_USE_PREGENERATED_RGB_TO_SPECTRUM_TABLES=${PBRT_USE_PREGENERATED_RGB_TO_SPECTRUM_TABLES}"
  ${PBRT_DUAL_BACKEND_CMAKE_ARGS})

foreach (backend optix sycl)
  set (backend_dir "${CMAKE_CURRENT_BINARY_DIR}/${backend}")
  set (backend_targets pbrt_exe)
  if (backend STREQUAL "sycl" AND PBRT_DUAL_TEST_SYCL_GPU)
    list (APPEND backend_targets imgtool)
  endif ()
  if (PBRT_USE_PREGENERATED_RGB_TO_SPECTRUM_TABLES)
    foreach (space srgb dci_p3 rec2020 aces)
      set (table "${PBRT_RGB_TO_SPECTRUM_TABLE_DIR}/rgbspectrum_${space}.cpp")
      if (NOT EXISTS "${table}")
        message (FATAL_ERROR "Missing pregenerated spectrum table: ${table}")
      endif ()
      configure_file ("${table}" "${backend_dir}/rgbspectrum_${space}.cpp" COPYONLY)
    endforeach ()
  endif ()

  if (backend STREQUAL "optix")
    set (gpu_args
      "-DPBRT_BUILD_SYCL_BACKEND=OFF"
      "-DPBRT_OPTIX_PATH=${PBRT_OPTIX_PATH}"
      "-DCMAKE_CUDA_COMPILER=${PBRT_DUAL_NVCC}"
      "-DCUDA_TOOLKIT_ROOT_DIR=${PBRT_DUAL_CUDA_ROOT}"
      "-DPBRT_GPU_SHADER_MODEL=${PBRT_GPU_SHADER_MODEL}")
    if (CMAKE_CUDA_HOST_COMPILER)
      list (APPEND gpu_args "-DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}"
            "-DCUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}")
    endif ()
    set (backend_dependency)
  else ()
    set (gpu_args "-DPBRT_BUILD_SYCL_BACKEND=ON" "-DCMAKE_CUDA_COMPILER=NOTFOUND")
    set (backend_dependency pbrt_optix_backend)
  endif ()

  # Embree generates configuration headers in its source directory. Serialize
  # both builds and reconfigure each time to restore the matching feature flags.
  ExternalProject_Add (pbrt_${backend}_backend
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
    BINARY_DIR "${backend_dir}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    PATCH_COMMAND ""
    CONFIGURE_COMMAND ""
    BUILD_COMMAND
      "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}" -B "${backend_dir}"
        -G "${CMAKE_GENERATOR}" ${backend_args} ${gpu_args}
      COMMAND "${CMAKE_COMMAND}" --build "${backend_dir}" --target ${backend_targets}
        --parallel "${PBRT_DUAL_BUILD_JOBS}"
    BUILD_ALWAYS TRUE
    BUILD_BYPRODUCTS "${PBRT_BACKEND_OUTPUT_DIR}/libpbrt_backend_${backend}.so"
    INSTALL_COMMAND ""
    DEPENDS ${backend_dependency})
endforeach ()

add_executable (pbrt_exe src/pbrt/cmd/pbrt_dual.cpp)
add_executable (pbrt::pbrt_exe ALIAS pbrt_exe)
set_target_properties (pbrt_exe PROPERTIES OUTPUT_NAME pbrt)
target_link_libraries (pbrt_exe PRIVATE ${CMAKE_DL_LIBS})
add_dependencies (pbrt_exe pbrt_optix_backend pbrt_sycl_backend)

enable_testing ()
foreach (backend optix sycl)
  add_test (NAME dual-backend-help-${backend}
            COMMAND pbrt_exe --gpu-backend ${backend} --help)
  add_test (NAME dual-backend-help-equals-${backend}
            COMMAND pbrt_exe --gpu-backend=${backend} --help)
  set_tests_properties (dual-backend-help-${backend} dual-backend-help-equals-${backend}
                        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach ()
add_test (NAME dual-backend-invalid COMMAND pbrt_exe --gpu-backend invalid)
set_tests_properties (dual-backend-invalid PROPERTIES WILL_FAIL TRUE)
add_test (NAME dual-backend-missing-value COMMAND pbrt_exe --gpu-backend)
set_tests_properties (dual-backend-missing-value PROPERTIES WILL_FAIL TRUE)

if (PBRT_DUAL_TEST_SYCL_GPU)
  add_test (NAME dual-backend-sycl-halton-instanced-medium
            COMMAND pbrt_exe --gpu --gpu-backend sycl --gpu-device 0 --nthreads 8
                    --quiet --outfile "${CMAKE_CURRENT_BINARY_DIR}/sycl-instance-medium.exr"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-instance-medium.pbrt")
  set_tests_properties (dual-backend-sycl-halton-instanced-medium PROPERTIES TIMEOUT 900)
  add_test (NAME dual-backend-sycl-repeatability
            COMMAND "${CMAKE_COMMAND}"
                    "-DPBRT=$<TARGET_FILE:pbrt_exe>"
                    "-DSCENE=${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-repeatability.pbrt"
                    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-repeatability.cmake")
  set_tests_properties (dual-backend-sycl-repeatability PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-sobol
            COMMAND "${CMAKE_COMMAND}"
                    "-DPBRT=$<TARGET_FILE:pbrt_exe>"
                    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
                    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                    "-DBACKEND_CACHE=${CMAKE_CURRENT_BINARY_DIR}/sycl/CMakeCache.txt"
                    "-DBACKEND_DIR=${PBRT_BACKEND_OUTPUT_DIR}"
                    "-DBACKEND_LIBRARY=${PBRT_BACKEND_OUTPUT_DIR}/libpbrt_backend_sycl.so"
                    "-DFLOAT_AS_DOUBLE=${PBRT_FLOAT_AS_DOUBLE}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-sobol.cmake")
  set_tests_properties (dual-backend-sycl-sobol PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  find_program (PBRT_SYCL_TEST_PYTHON NAMES python3)
  if (NOT PBRT_SYCL_TEST_PYTHON)
    message (FATAL_ERROR "Python 3 is required for the SYCL camera tests.")
  endif ()
  add_test (NAME dual-backend-sycl-cameras
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-cameras.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_SOURCE_DIR}"
                    "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-cameras PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-user-geometry
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-user-geometry.py"
                    "$<TARGET_FILE:pbrt_exe>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-user-geometry.pbrt"
                    "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-user-geometry PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-instances
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-instances.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-instances PROPERTIES TIMEOUT 10800 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-film
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-film.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}/sycl/imgtool"
                    "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-film PROPERTIES TIMEOUT 10800 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-bilinear
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-bilinear.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-bilinear PROPERTIES TIMEOUT 10800 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-subsurface
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-subsurface.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-subsurface PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-image-textures
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-image-textures.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-image-textures PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
  add_test (NAME dual-backend-sycl-alpha
            COMMAND "${PBRT_SYCL_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl-alpha.py"
                    "$<TARGET_FILE:pbrt_exe>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties (dual-backend-sycl-alpha PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
endif ()
