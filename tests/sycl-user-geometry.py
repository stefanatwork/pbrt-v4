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

pbrt, scene, output = map(Path, sys.argv[1:])


def render(name, scene_file, backend, run):
    image = output / f"sycl-user-geometry-{name}-{backend}-{run}.pfm"
    command = [str(pbrt), "--nthreads", "8", "--spp", "8", "--seed", "17",
               "--quiet", "--outfile", str(image)]
    if backend == "sycl":
        command.extend(["--gpu", "--gpu-backend", "sycl", "--gpu-device", "0"])
    else:
        command.append("--wavefront")
    result = subprocess.run(command + [str(scene_file)], capture_output=True, text=True,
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


area_light = """AttributeBegin
Translate 1.5 1.5 -1
AreaLightSource "diffuse" "rgb L" [20 18 16] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0.2 0.2 0.2]
Shape "sphere" "float radius" [0.5]
AttributeEnd"""
scene_text = scene.read_text()
if scene_text.count(area_light) != 1:
    raise RuntimeError("User geometry test scene has changed")
point_scene = output / "sycl-user-geometry-point.pbrt"
point_scene.write_text(scene_text.replace(
    area_light, 'LightSource "point" "point3 from" [1.5 1.5 -1] "rgb I" [20 18 16]'))

for name, scene_file in (("area", scene), ("point", point_scene)):
    cpu = pixels(render(name, scene_file, "cpu", 1))
    gpu_data = render(name, scene_file, "sycl", 1)
    if hashlib.sha256(gpu_data).digest() != hashlib.sha256(
            render(name, scene_file, "sycl", 2)).digest():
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
