#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

from sycl_test_utils import compare, render as timed_render

pbrt, output = map(Path, sys.argv[1:])


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data))


def png(path, channels, binary=False, width=16, height=16):
    data = bytearray()
    for y in range(height):
        data.append(0)
        for x in range(width):
            if channels == 1:
                data.append((0 if x < width // 2 else 255) if binary else 50 + 10 * x)
            else:
                data.extend((50 + 10 * x, 40 + 10 * y, 120))
                if channels == 4:
                    data.append((17 * x + 29 * y) % 256)
    header = struct.pack(">IIBBBBB", width, height, 8, {1: 0, 3: 2, 4: 6}[channels],
                         0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def render(scene, backend, run, average=False, uploads=None, threads=None):
    name = scene.stem.split("sycl-image-textures-", 1)[-1]
    if backend == "sycl":
        name += "-bindless"
    extra_args = ["--disable-image-textures"] if average else []
    if threads is not None:
        extra_args += ["--nthreads", str(threads)]
    image = timed_render(
        pbrt, output, "sycl-image-textures", name, scene, backend, 16, run,
        extra_args=extra_args)
    if backend == "sycl":
        expected = "Created SYCL bindless image"
        log = image.with_suffix(".log").read_text()
        if expected not in log:
            raise RuntimeError(f"{name}: requested image sampling path was not used")
        if uploads is not None and log.count(expected) != uploads:
            raise RuntimeError(f"{name}: duplicate or missing cached image uploads")
    return image.read_bytes()


def pixels(data):
    magic, dimensions, scale, payload = data.split(b"\n", 3)
    width, height = map(int, dimensions.split())
    if magic != b"PF" or len(payload) != width * height * 3 * 4:
        raise RuntimeError("Invalid RGB PFM image")
    values = struct.unpack(("<" if float(scale) < 0 else ">") +
                           f"{width * height * 3}f", payload)
    if not all(map(math.isfinite, values)):
        raise RuntimeError("Nonfinite image pixels")
    return values


rgb = output / "sycl-image-textures-rgb.png"
gray = output / "sycl-image-textures-gray.png"
mask = output / "sycl-image-textures-mask.png"
rgba = output / "sycl-image-textures-rgba.png"
png(rgb, 3)
png(gray, 1)
png(mask, 1, binary=True)
png(rgba, 4, width=19, height=11)
floating = output / "sycl-image-textures-float.pfm"
float_values = [value for y in range(16) for x in range(16)
                for value in (0.15 + 0.03 * x, 0.2 + 0.02 * y, 0.4)]
floating.write_bytes(b"PF\n16 16\n-1.0\n" +
                     struct.pack(f"<{len(float_values)}f", *float_values))

cases = []
for filter_name in ("point", "bilinear", "trilinear", "ewa"):
    modes = ("scaled", "modulated", "average") if filter_name == "ewa" else (
        "scaled", "modulated")
    if filter_name == "bilinear":
        modes += ("basic", "mix")
    for mode in modes:
        cases.append((f"{filter_name}-{mode}", filter_name, mode, "repeat", rgb,
                      rgb if filter_name == "bilinear" else gray,
                      "0 0  16 0  16 16  0 16", False))

for wrap in ("repeat", "clamp", "black", "octahedralsphere"):
    cases.append((f"bilinear-{wrap}-rgba", "bilinear", "modulated", wrap, rgba,
                  rgba, "-0.2 -0.2  1.2 -0.2  1.2 1.2  -0.2 1.2", False))
for filter_name in ("point", "trilinear", "ewa"):
    cases.append((f"{filter_name}-black-rgba", filter_name, "modulated", "black",
                  rgba, rgba, ("-0.2 -0.2  1.2 -0.2  1.2 1.2  -0.2 1.2"
                               if filter_name == "point" else
                               "-8 -1  24 -1  24 3  -8 3"), False))
cases.append(("bilinear-black-gray", "bilinear", "basic", "black", gray, gray,
              "-0.2 -0.2  1.2 -0.2  1.2 1.2  -0.2 1.2", False))
cases.append(("bilinear-invert-rgba", "bilinear", "modulated", "repeat", rgba, rgba,
              "0 0  1 0  1 1  0 1", True))
cases.append(("ewa-zero-footprint-rgba", "ewa", "modulated", "repeat", rgba, rgba,
              "0.3 0.4  0.3 0.4  0.3 0.4  0.3 0.4", False))
cases.append(("bilinear-float", "bilinear", "modulated", "repeat", floating, floating,
              "0 0  1 0  1 1  0 1", False))
cases.append(("bilinear-gamma-gray", "bilinear", "modulated", "repeat", rgb, gray,
              "0 0  1 0  1 1  0 1", False))

for name, filter_name, mode, wrap, rgb_image, gray_image, uv, invert in cases:
    texture = "rgb" if mode == "basic" else "scaled" if mode == "average" else mode
    average = mode == "average"
    material = f'Material "diffuse" "texture reflectance" ["{texture}"]'
    gray_filter = filter_name
    gray_options = ('"string encoding" ["gamma 2.2"]'
                    if name == "bilinear-gamma-gray" else "")
    if mode == "mix":
        gray_image = mask
        gray_filter = "point"
        material = '''
MakeNamedMaterial "image" "string type" ["diffuse"] "texture reflectance" ["rgb"]
MakeNamedMaterial "constant" "string type" ["diffuse"] "rgb reflectance" [0.1 0.1 0.1]
Material "mix" "string materials" ["image" "constant"] "texture amount" ["gray"]
'''
    scene = output / f"sycl-image-textures-{name}.pbrt"
    scene.write_text(f'''
Film "rgb" "bool savefp16" [false] "integer xresolution" [64] "integer yresolution" [64]
Sampler "halton" "integer pixelsamples" [16]
Integrator "path" "integer maxdepth" [1]
LookAt 0 0 -4  0 0 0  0 1 0
Camera "perspective" "float fov" [45]
WorldBegin
LightSource "point" "point3 from" [0 1 -2] "rgb I" [15 15 15]
Texture "rgb" "spectrum" "imagemap" "string filename" ["{rgb_image}"] "string filter" ["{filter_name}"] "string wrap" ["{wrap}"]
Texture "scaled" "spectrum" "scale" "texture tex" ["rgb"] "float scale" [0.8]
Texture "gray" "float" "imagemap" "string filename" ["{gray_image}"] "string filter" ["{gray_filter}"] "string wrap" ["{wrap}"] "bool invert" [{str(invert).lower()}] {gray_options}
Texture "modulated" "spectrum" "scale" "texture tex" ["scaled"] "texture scale" ["gray"]
{material}
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-2 -2 0  2 -2 0  2 2 0  -2 2 0]
    "point2 uv" [{uv}]
''')
    cpu = pixels(render(scene, "cpu", 1, average))
    uploads = 1 if rgb_image == gray_image and filter_name == gray_filter else 2
    gpu_data = render(scene, "sycl", 1, average, uploads=uploads)
    if hashlib.sha256(gpu_data).digest() != hashlib.sha256(
            render(scene, "sycl", 2, average, uploads=uploads)).digest():
        raise RuntimeError(f"{name}: repeated SYCL renders differ")
    gpu = pixels(gpu_data)
    if len(cpu) != len(gpu) or not all(math.isfinite(x) for x in cpu + gpu):
        raise RuntimeError(f"{name}: invalid CPU or SYCL pixels")
    energy = sum(x * x for x in cpu)
    if energy == 0:
        raise RuntimeError(f"{name}: blank CPU reference")
    error = sum((x - y) ** 2 for x, y in zip(cpu, gpu)) / energy
    print(f"{name} CPU/SYCL relative squared error: {error:.6g}")
    if error > 0.001:
        raise RuntimeError(f"{name}: CPU/SYCL images differ excessively")

software_rejected_scene = scene
scene = output / "sycl-image-textures-concurrent-uploads.pbrt"
parts = ['''
Film "rgb" "bool savefp16" [false] "integer xresolution" [64] "integer yresolution" [64]
Sampler "halton" "integer pixelsamples" [16]
Integrator "path" "integer maxdepth" [1]
LookAt 0 0 -4  0 0 0  0 1 0
Camera "perspective" "float fov" [45]
WorldBegin
LightSource "point" "point3 from" [0 1 -2] "rgb I" [15 15 15]
''']
for i in range(64):
    texture_file = output / f"sycl-image-textures-concurrent-{i}.png"
    texture_file.write_bytes(rgb.read_bytes())
    x, y = -2 + (i % 8) * 0.5, -2 + (i // 8) * 0.5
    parts.append(f'''
Texture "image-{i}" "spectrum" "imagemap" "string filename" ["{texture_file}"]
Material "diffuse" "texture reflectance" ["image-{i}"]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [{x} {y} 0  {x + 0.5} {y} 0
                 {x + 0.5} {y + 0.5} 0  {x} {y + 0.5} 0]
    "point2 uv" [0 0  1 0  1 1  0 1]
''')
scene.write_text("".join(parts))
cpu = pixels(render(scene, "cpu", 1, threads=16))
for run in range(1, 5):
    gpu = pixels(render(scene, "sycl", run, uploads=64, threads=16))
    compare(f"concurrent uploads run {run}", cpu, gpu, 0.001)

result = subprocess.run(
    [str(pbrt.resolve()), "--gpu", "--gpu-backend", "sycl", "--gpu-device", "0",
     "--nthreads", "2", "--spp", "1", "--quiet",
     "--outfile", str(output / "sycl-image-textures-software-rejected.pfm"),
     str(software_rejected_scene)],
    env={**os.environ, "PBRT_SYCL_BINDLESS_IMAGES": "0"},
    capture_output=True, text=True, timeout=120)
log = result.stdout + result.stderr
(output / "sycl-image-textures-software-rejected.log").write_text(log)
if result.returncode != 1 or "no longer compiled into device code" not in log:
    raise RuntimeError(f"Software-only SYCL image sampling was not rejected:\n{log}")
