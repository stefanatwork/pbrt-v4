#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import math
from pathlib import Path
import struct
import subprocess
import sys

pbrt, source, output = map(Path, sys.argv[1:])
scene_template = (source / "tests/sycl-repeatability.pbrt").read_text()
scene_template = scene_template.replace('"integer xresolution" [128]', '"integer xresolution" [32]')
scene_template = scene_template.replace('"integer yresolution" [128]', '"integer yresolution" [32]')
camera_line = 'Camera "perspective" "float fov" [45]'
look_at = "LookAt 0 1 -5  0 0 0  0 1 0"
if camera_line not in scene_template or look_at not in scene_template:
    raise RuntimeError("Camera test scene template has changed")

motion = """TransformTimes 0 1
ActiveTransform StartTime
LookAt 0 1 -5  0 0 0  0 1 0
ActiveTransform EndTime
LookAt 1.5 1 -5  0 0 0  0 1 0
ActiveTransform All"""
lens = source / "tests/sycl-simple-lens.dat"
cameras = {
    "perspective": camera_line,
    "orthographic": 'Camera "orthographic" "float lensradius" [0.05] "float focaldistance" [5]',
    "spherical-equalarea": 'Camera "spherical" "string mapping" ["equalarea"]',
    "spherical-equirectangular": 'Camera "spherical" "string mapping" ["equirectangular"]',
    "realistic": (
        f'Camera "realistic" "string lensfile" ["{lens}"] "float focusdistance" [5] '
        '"float aperturediameter" [12]'
    ),
    "realistic-aperture": (
        f'Camera "realistic" "string lensfile" ["{lens}"] "float focusdistance" [5] '
        '"float aperturediameter" [12] "string aperture" ["gaussian"]'
    ),
}


def read_pfm(path):
    with path.open("rb") as f:
        if f.readline().strip() != b"PF":
            raise RuntimeError(f"Expected RGB PFM: {path}")
        width, height = map(int, f.readline().split())
        scale = float(f.readline())
        data = f.read()
        count = width * height * 3
        if len(data) != count * 4:
            raise RuntimeError(f"Incorrect image size: {path}")
        return struct.unpack(("<" if scale < 0 else ">") + f"{count}f", data)


def render(name, scene, backend):
    scene_path = output / f"sycl-camera-{name}.pbrt"
    image = output / f"sycl-camera-{name}-{backend}.pfm"
    scene_path.write_text(scene)
    command = [str(pbrt), "--nthreads", "8", "--spp", "4", "--seed", "17",
               "--quiet", "--outfile", str(image)]
    if backend == "sycl":
        command.extend(["--gpu", "--gpu-backend", "sycl", "--gpu-device", "0"])
    else:
        command.append("--wavefront")
    result = subprocess.run(command + [str(scene_path)], capture_output=True, text=True,
                            timeout=900)
    if result.returncode:
        raise RuntimeError(f"{name} {backend} failed:\n{result.stdout}\n{result.stderr}")
    return read_pfm(image)


def compare(name, cpu, gpu):
    if not all(math.isfinite(x) for x in cpu + gpu):
        raise RuntimeError(f"{name}: non-finite pixel")
    energy = sum(x * x for x in cpu)
    if energy == 0:
        raise RuntimeError(f"{name}: blank reference image")
    error = sum((x - y) ** 2 for x, y in zip(cpu, gpu)) / energy
    print(f"{name}: relative squared error {error:.6g}", flush=True)
    if error > 0.001:
        raise RuntimeError(f"{name}: CPU/SYCL images differ excessively")
    return energy


for name, camera in cameras.items():
    static_image = None
    for animated in (False, True):
        test_name = f"{name}-{'animated' if animated else 'static'}"
        scene = scene_template.replace(camera_line, camera)
        if animated:
            scene = scene.replace(look_at, motion)
        cpu = render(test_name, scene, "cpu")
        gpu = render(test_name, scene, "sycl")
        energy = compare(test_name, cpu, gpu)
        if not animated:
            static_image = gpu
        elif sum((x - y) ** 2 for x, y in zip(static_image, gpu)) < 0.01 * energy:
            raise RuntimeError(f"{test_name}: camera motion had no effect")

for sampler, camera_name in (("sobol", "spherical-equalarea"),
                             ("zsobol", "spherical-equirectangular"),
                             ("paddedsobol", "orthographic"),
                             ("pmj02bn", "realistic-aperture")):
    test_name = f"{sampler}-{camera_name}-animated"
    scene = scene_template.replace(camera_line, cameras[camera_name]).replace(look_at, motion)
    scene = scene.replace('Sampler "independent"', f'Sampler "{sampler}"')
    compare(test_name, render(test_name, scene, "cpu"), render(test_name, scene, "sycl"))
