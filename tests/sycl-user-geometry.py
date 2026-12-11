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

pbrt, scene, output = map(Path, sys.argv[1:])


def render(name, scene_file, backend, run, quiet=True, env=None):
    image = output / f"sycl-user-geometry-{name}-{backend}-{run}.pfm"
    command = [str(pbrt), "--nthreads", "8", "--spp", "8", "--seed", "17",
               "--outfile", str(image)]
    if quiet:
        command.append("--quiet")
    if backend == "sycl":
        command.extend(["--gpu", "--gpu-backend", "sycl", "--gpu-device", "0"])
    else:
        command.append("--wavefront")
    result = subprocess.run(command + [str(scene_file)], capture_output=True, text=True,
                            timeout=900,
                            env=None if env is None else {**os.environ, **env})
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

empty_shadow_scene = output / "sycl-user-geometry-empty-shadow.pbrt"
empty_shadow_scene.write_text(scene_text.replace(area_light, '''
MakeNamedMedium "fog" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
MediumInterface "fog" ""
LightSource "point" "point3 from" [1.5 1.5 -1] "rgb I" [0 0 0]
'''))
empty_shadow = pixels(render("empty-shadow", empty_shadow_scene, "sycl", 1))
if not all(x == 0 for x in empty_shadow):
    raise RuntimeError("empty-shadow: expected a black image with a zero-power light")
print("Empty medium-shadow queue rendered successfully")

medium_shadow_scene = output / "sycl-user-geometry-medium-shadow.pbrt"
medium_shadow_scene.write_text(scene_text.replace(
    'Integrator "path" "integer maxdepth" [3]',
    'Integrator "volpath" "integer maxdepth" [2]').replace("WorldBegin", """WorldBegin
AttributeBegin
MakeNamedMedium "clear" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
MediumInterface "clear" ""
Material "interface"
Shape "sphere" "float radius" [1.3]
AttributeEnd
"""))

for name, scene_file in (("medium-shadow", medium_shadow_scene),
                         ("area", scene), ("point", point_scene)):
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

for name, scene_file in (("medium", medium_shadow_scene), ("vacuum", scene)):
    quiet_image = render(f"deferred-waits-{name}", scene_file, "sycl", "quiet")
    for mode, quiet, env in (("progress", False, None),
                             ("stats", True, {"PBRT_SYCL_KERNEL_STATS": "1"})):
        if quiet_image != render(f"deferred-waits-{name}", scene_file, "sycl", mode,
                                 quiet, env):
            raise RuntimeError(f"deferred-waits-{name}: {mode} and quiet images differ")
