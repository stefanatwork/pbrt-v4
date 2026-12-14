
cmake_minimum_required (VERSION 3.12)

if (MSVC)
    add_definitions(/D _CRT_SECURE_NO_WARNINGS /Dstrdup=_strdup
            /wd4018 /wd4100 /wd4101 /wd4127 /wd4146 /wd4232 /wd4242 /wd4244 /wd4245 /wd4267 /wd4305 /wd4309
            /wd4310 /wd4334 /wd4456 /wd4464 /wd4668 /wd4701 /wd4703 /wd4711 /wd4756 /wd4820 /wd5045 /wd5250)
endif ()

###########################################################################
# stb

set (STB_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/stb PARENT_SCOPE)

###########################################################################
# filesystem

set (FILESYSTEM_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/filesystem PARENT_SCOPE)

###########################################################################
# libdeflate

add_subdirectory (libdeflate)

set (LIBDEFLATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/libdeflate PARENT_SCOPE)
set (LIBDEFLATE_LIBRARIES deflate::deflate PARENT_SCOPE)

set_property (TARGET deflate PROPERTY FOLDER "ext")

###########################################################################
# zlib

find_package (ZLIB)
if (NOT ZLIB_FOUND)
    # Build zlib
    set (ZLIB_BUILD_STATIC_LIBS ON CACHE BOOL " " FORCE)
    set (ZLIB_BUILD_SHARED_LIBS OFF CACHE BOOL " " FORCE)
    add_subdirectory (zlib)

    # Set as CACHE variables so they are visible to OpenEXR find_package
    set (ZLIB_LIBRARIES zlibstatic CACHE STRING "zlib library" FORCE)
    set (ZLIB_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/zlib ${CMAKE_CURRENT_BINARY_DIR}/zlib CACHE STRING "zlib include dirs" FORCE)
    set (ZLIB_LIBRARY zlibstatic CACHE STRING "zlib library" FORCE)
    set (ZLIB_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/zlib ${CMAKE_CURRENT_BINARY_DIR}/zlib CACHE STRING "zlib include dir" FORCE)
    set (ZLIB_FOUND TRUE CACHE BOOL "zlib found" FORCE)

    set_property (TARGET zlibstatic PROPERTY FOLDER "ext")

    add_library (ZLIB::ZLIB ALIAS zlibstatic)
    include_directories(${ZLIB_INCLUDE_DIRS})  # yuck, but so openexr/ptex can find zlib.h...
endif ()

if (TARGET zlibstatic)
  # zconf.h is generated into the zlib build directory.
  list (APPEND ZLIB_INCLUDE_DIRS ${CMAKE_BINARY_DIR}/src/ext/zlib)
  list (REMOVE_DUPLICATES ZLIB_INCLUDE_DIRS)
endif ()

set (ZLIB_INCLUDE_DIRS ${ZLIB_INCLUDE_DIRS} PARENT_SCOPE)
set (ZLIB_LIBRARIES ${ZLIB_LIBRARIES} PARENT_SCOPE)

###########################################################################
# openexr

find_package(OpenEXR)

###########################################################################
# ptex

set (PTEX_BUILD_SHARED_LIBS OFF CACHE BOOL " " FORCE)

set (CMAKE_MACOSX_RPATH 1)
if (WIN32)
    add_definitions (/DPTEX_STATIC)
endif ()

add_subdirectory (ptex)

set_property (TARGET Ptex_static ptxinfo halftest ftest rtest wtest PROPERTY FOLDER "ext/ptex")

set (PTEX_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/ptex/src/ptex PARENT_SCOPE)

###########################################################################
# double-conversion

add_subdirectory (double-conversion)

set (DOUBLE_CONVERSION_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/double-conversion PARENT_SCOPE)

set_property (TARGET double-conversion PROPERTY FOLDER "ext")
if (TARGET cctest)
  set_property (TARGET cctest PROPERTY FOLDER "ext")
endif()

###########################################################################
# nanovdb

set (NANOVDB_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/openvdb/nanovdb PARENT_SCOPE)

###########################################################################
# FLIP

set (FLIP_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/flip PARENT_SCOPE)

add_library (flip_lib STATIC ${CMAKE_CURRENT_SOURCE_DIR}/flip/flip.cpp)

set_property (TARGET flip_lib PROPERTY FOLDER "ext")

###########################################################################
# utf8proc

set (UTF8PROC_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/utf8proc PARENT_SCOPE)

add_subdirectory (utf8proc)

###########################################################################
# qoi

set (QOI_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/qoi PARENT_SCOPE)

###########################################################################
# embree

set (EMBREE_STATIC_LIB ON CACHE BOOL "" FORCE)
set (EMBREE_TUTORIALS OFF CACHE BOOL "" FORCE)
set (EMBREE_RAY_PACKETS ${PBRT_BUILD_SYCL_BACKEND} CACHE BOOL "" FORCE)
set (EMBREE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set (EMBREE_ISPC_SUPPORT OFF CACHE BOOL "" FORCE)
set (EMBREE_SYCL_SUPPORT ${PBRT_BUILD_SYCL_BACKEND} CACHE BOOL "" FORCE)
set (EMBREE_TESTING_INSTALL_DEPENDENCIES OFF CACHE BOOL "" FORCE)
set (EMBREE_ZIP_MODE OFF CACHE BOOL "" FORCE)
set (EMBREE_TBB_SUPPORT OFF CACHE BOOL "" FORCE)
# pbrt offsets spawned rays itself; Embree's radius-based cutoff also drops
# valid intersections with nearby curves.
set (EMBREE_CURVE_SELF_INTERSECTION_AVOIDANCE_FACTOR 0.0 CACHE STRING "" FORCE)

add_subdirectory (embree)

set (EMBREE_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/embree/include PARENT_SCOPE)
set (EMBREE_LIBRARIES embree PARENT_SCOPE)

set_property (TARGET embree PROPERTY FOLDER "ext")

###########################################################################
# glfw / glad

set (GLFW_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/glfw/include PARENT_SCOPE)
set (GLAD_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/glad/include PARENT_SCOPE)

set (GLFW_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
set (GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set (GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set (GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

add_subdirectory (glfw)
add_subdirectory (glad)

set_property (TARGET glfw PROPERTY FOLDER "ext")
set_property (TARGET glad PROPERTY FOLDER "ext")
