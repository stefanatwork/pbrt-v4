file (STRINGS "${BACKEND_CACHE}" compiler_line REGEX "^CMAKE_CXX_COMPILER(:[^=]+)?=")
if (NOT compiler_line)
  message (FATAL_ERROR "Cannot find the SYCL compiler in ${BACKEND_CACHE}")
endif ()
string (REGEX REPLACE "^[^=]*=" "" compiler "${compiler_line}")
set (test_executable "${OUTPUT_DIR}/sycl-sobol-test")
set (float_definition)
if (FLOAT_AS_DOUBLE)
  list (APPEND float_definition -DPBRT_FLOAT_AS_DOUBLE)
endif ()
execute_process (
  COMMAND "${compiler}" -std=c++17 -O2 -DNDEBUG -fsycl
          -DPBRT_BUILD_SYCL_BACKEND -DPBRT_SYCL_KERNELS_ENABLED ${float_definition}
          "-I${SOURCE_DIR}/src" "-I${SOURCE_DIR}/src/ext"
          "${SOURCE_DIR}/tests/sycl-sobol.cpp" "${BACKEND_LIBRARY}"
          "-Wl,-rpath,${BACKEND_DIR}" -o "${test_executable}"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if (NOT result STREQUAL "0")
  message (FATAL_ERROR "Failed to build the SYCL Sobol test (${result}):\n${output}\n${error}")
endif ()
execute_process (COMMAND "${test_executable}"
                 RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error
                 TIMEOUT 300)
if (NOT result STREQUAL "0")
  message (FATAL_ERROR "Sobol CPU/SYCL sample comparison failed (${result}):\n${output}\n${error}")
endif ()
foreach (invalid --invalid-index --invalid-resolution)
  execute_process (COMMAND "${test_executable}" "${invalid}"
                   RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error
                   TIMEOUT 30)
  if (result STREQUAL "0" OR
      NOT "${output}${error}" MATCHES "exceed the 52-bit index")
    message (FATAL_ERROR "Sobol ${invalid} was not rejected as expected (${result}):\n${output}\n${error}")
  endif ()
endforeach ()

file (READ "${SOURCE_DIR}/tests/sycl-repeatability.pbrt" scene_template)
foreach (sampler sobol zsobol paddedsobol pmj02bn)
  set (strategy_hashes)
  if (sampler STREQUAL "pmj02bn")
    set (strategies default)
  elseif (sampler STREQUAL "sobol")
    set (strategies none permutedigits fastowen owen)
  else ()
    set (strategies fastowen)
  endif ()
  foreach (strategy IN LISTS strategies)
    if (strategy STREQUAL "default")
      set (randomization "")
    else ()
      set (randomization " \"string randomization\" [\"${strategy}\"]")
    endif ()
    string (REPLACE "Sampler \"independent\" \"integer pixelsamples\" [4]"
                    "Sampler \"${sampler}\"${randomization} \"integer pixelsamples\" [4]"
                    scene "${scene_template}")
    if (scene STREQUAL scene_template)
      message (FATAL_ERROR "Could not substitute the sampler in the test scene")
    endif ()
    set (scene_file "${OUTPUT_DIR}/sycl-${sampler}-${strategy}.pbrt")
    file (WRITE "${scene_file}" "${scene}")
    foreach (run RANGE 1 2)
      set (image "${OUTPUT_DIR}/sycl-${sampler}-${strategy}-${run}.pfm")
      execute_process (
        COMMAND "${CMAKE_COMMAND}" -E env --unset=PBRT_SYCL_USM_KIND
                "${PBRT}" --gpu --gpu-backend sycl --gpu-device 0 --nthreads 8
                --spp 4 --seed 17 --quiet --outfile "${image}" "${scene_file}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 900)
      if (NOT result STREQUAL "0")
        message (FATAL_ERROR "${sampler} ${strategy} render ${run} failed (${result}):\n${output}\n${error}")
      endif ()
      file (SHA256 "${image}" hash)
      if (run EQUAL 1)
        set (reference_hash "${hash}")
      elseif (NOT hash STREQUAL reference_hash)
        message (FATAL_ERROR "${sampler} ${strategy} renders differ")
      endif ()
    endforeach ()
    if (strategy STREQUAL "fastowen" OR strategy STREQUAL "default")
      set (image "${OUTPUT_DIR}/sycl-${sampler}-${strategy}-host.pfm")
      execute_process (
        COMMAND "${CMAKE_COMMAND}" -E env PBRT_SYCL_USM_KIND=host
                "${PBRT}" --gpu --gpu-backend sycl --gpu-device 0 --nthreads 8
                --spp 4 --seed 17 --quiet --outfile "${image}" "${scene_file}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 900)
      if (NOT result STREQUAL "0")
        message (FATAL_ERROR "${sampler} host-USM render failed (${result}):\n${output}\n${error}")
      endif ()
      file (SHA256 "${image}" host_hash)
      if (NOT host_hash STREQUAL reference_hash)
        message (FATAL_ERROR "${sampler} shared and host-USM renders differ")
      endif ()
    endif ()
    list (FIND strategy_hashes "${reference_hash}" duplicate)
    if (NOT duplicate EQUAL -1)
      message (FATAL_ERROR "${sampler} ${strategy} produced the same image as another strategy")
    endif ()
    list (APPEND strategy_hashes "${reference_hash}")
  endforeach ()
endforeach ()
