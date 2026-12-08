#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import hashlib
import math
from pathlib import Path
import struct
import subprocess
import sys
import zlib

pbrt, output = map(Path, sys.argv[1:])


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data))


def png(path, channels):
    size = 16
    data = bytearray()
    for y in range(size):
        data.append(0)
        for x in range(size):
            if channels == 1:
                data.append(50 + 10 * x)
            else:
                data.extend((50 + 10 * x, 40 + 10 * y, 120))
    header = struct.pack(">IIBBBBB", size, size, 8, 0 if channels == 1 else 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def render(scene, backend, run, average=False):
    image = output / f"sycl-image-textures-{scene.stem}-{backend}-{run}.pfm"
    command = [str(pbrt), "--nthreads", "8", "--spp", "16", "--seed", "17",
               "--quiet", "--outfile", str(image)]
    if backend == "sycl":
        command.extend(["--gpu", "--gpu-backend", "sycl", "--gpu-device", "0"])
    else:
        command.append("--wavefront")
    if average:
        command.append("--disable-image-textures")
    result = subprocess.run(command + [str(scene)], capture_output=True, text=True,
                            timeout=900)
    if result.returncode:
        raise RuntimeError(f"{backend} render failed:\n{result.stdout}\n{result.stderr}")
    return image.read_bytes()


def pixels(data):
    magic, dimensions, scale, payload = data.split(b"\n", 3)
    width, height = map(int, dimensions.split())
    if magic != b"PF" or len(payload) != width * height * 3 * 4:
        raise RuntimeError("Invalid RGB PFM image")
    return struct.unpack(("<" if float(scale) < 0 else ">") + f"{width * height * 3}f",
                         payload)


rgb = output / "sycl-image-textures-rgb.png"
gray = output / "sycl-image-textures-gray.png"
png(rgb, 3)
png(gray, 1)

for filter_name in ("point", "bilinear", "trilinear", "ewa"):
    modes = ("scaled", "modulated", "average") if filter_name == "ewa" else (
        "scaled", "modulated")
    for mode in modes:
        name = f"{filter_name}-{mode}"
        texture = "scaled" if mode == "average" else mode
        average = mode == "average"
        scene = output / f"sycl-image-textures-{name}.pbrt"
        scene.write_text(f'''
Film "rgb" "bool savefp16" [false] "integer xresolution" [64] "integer yresolution" [64]
Sampler "halton" "integer pixelsamples" [16]
Integrator "path" "integer maxdepth" [1]
LookAt 0 0 -4  0 0 0  0 1 0
Camera "perspective" "float fov" [45]
WorldBegin
LightSource "point" "point3 from" [0 1 -2] "rgb I" [15 15 15]
Texture "rgb" "spectrum" "imagemap" "string filename" ["{rgb}"] "string filter" ["{filter_name}"]
Texture "scaled" "spectrum" "scale" "texture tex" ["rgb"] "float scale" [0.8]
Texture "gray" "float" "imagemap" "string filename" ["{rgb if filter_name == "bilinear" else gray}"] "string filter" ["{filter_name}"]
Texture "modulated" "spectrum" "scale" "texture tex" ["scaled"] "texture scale" ["gray"]
Material "diffuse" "texture reflectance" ["{texture}"]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-2 -2 0  2 -2 0  2 2 0  -2 2 0]
    "point2 uv" [0 0  16 0  16 16  0 16]
''')
        cpu = pixels(render(scene, "cpu", 1, average))
        gpu_data = render(scene, "sycl", 1, average)
        if hashlib.sha256(gpu_data).digest() != hashlib.sha256(
                render(scene, "sycl", 2, average)).digest():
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
