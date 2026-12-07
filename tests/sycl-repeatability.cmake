foreach (run RANGE 1 5)
  set (image "${OUTPUT_DIR}/sycl-repeatability-${run}.pfm")
  execute_process (
    COMMAND "${PBRT}" --gpu --gpu-backend sycl --gpu-device 0 --nthreads 16
            --spp 4 --seed 0 --quiet --outfile "${image}" "${SCENE}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
    TIMEOUT 900)
  if (NOT result STREQUAL "0")
    message (FATAL_ERROR "SYCL render ${run} failed (${result}):\n${output}\n${error}")
  endif ()

  # PFM has no per-render metadata, so its hash reflects the pixel data.
  if (run EQUAL 1)
    file (SHA256 "${image}" reference_hash)
  else ()
    file (SHA256 "${image}" image_hash)
    if (NOT image_hash STREQUAL reference_hash)
      message (FATAL_ERROR "SYCL renders 1 and ${run} differ: ${image}")
    endif ()
  endif ()
endforeach ()
