#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import math
from pathlib import Path
import struct
import subprocess
import sys

pbrt, output = map(Path, sys.argv[1:])


def render(name, scene, backend):
    image = output / f"sycl-subsurface-{name}-{backend}.pfm"
    spp = "1" if name == "empty" else "1024"
    command = [str(pbrt), "--nthreads", "8", "--spp", spp, "--seed", "17",
               "--quiet", "--outfile", str(image)]
    command += (["--gpu", "--gpu-backend", "sycl", "--gpu-device", "0"]
                if backend == "sycl" else ["--wavefront"])
    result = subprocess.run(command + [str(scene)], capture_output=True, text=True,
                            timeout=900)
    if result.returncode:
        raise RuntimeError(f"{name} {backend} render failed:\n"
                           f"{result.stdout}\n{result.stderr}")
    magic, dimensions, scale, data = image.read_bytes().split(b"\n", 3)
    width, height = map(int, dimensions.split())
    if magic != b"PF" or len(data) != width * height * 3 * 4:
        raise RuntimeError("Invalid RGB PFM image")
    values = struct.unpack(("<" if float(scale) < 0 else ">") +
                           f"{width * height * 3}f", data)
    if not all(math.isfinite(x) for x in values):
        raise RuntimeError(f"{name} {backend}: nonfinite pixels")
    return values


# Eta 1 removes surface reflection, so the nonempty cases require subsurface transport.
template = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [32] "integer yresolution" [32]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [3]
LookAt 0 0 -5  0 0 0  0 1 0
Camera "perspective" "float fov" [35]
WorldBegin
LightSource "point" "point3 from" [-2 3 -3] "rgb I" [30 30 30]
AttributeBegin
Material "subsurface" "rgb sigma_a" [0.1 0.1 0.1]
    "rgb sigma_s" [1 1 1] "float eta" [1]
SHAPE
AttributeEnd
'''

for name, shape in (
    ("sphere", 'Shape "sphere" "float radius" [1]'),
    ("mesh", '''Shape "trianglemesh"
        "point3 P" [-0.75 -0.75 -0.75  0.75 -0.75 -0.75
                     0.75 0.75 -0.75  -0.75 0.75 -0.75
                    -0.75 -0.75 0.75  0.75 -0.75 0.75
                     0.75 0.75 0.75  -0.75 0.75 0.75]
        "integer indices" [0 2 1  0 3 2  4 5 6  4 6 7
                           0 1 5  0 5 4  1 2 6  1 6 5
                           2 3 7  2 7 6  3 0 4  3 4 7]'''),
    ("empty", 'Translate 20 0 0\nShape "sphere" "float radius" [1]'),
):
    scene = output / f"sycl-subsurface-{name}.pbrt"
    scene.write_text(template.replace("SHAPE", shape))
    cpu = render(name, scene, "cpu")
    gpu = render(name, scene, "sycl")
    if name == "empty":
        if any(cpu) or any(gpu):
            raise RuntimeError("empty: expected black CPU and SYCL images")
        print("Empty subsurface queue rendered successfully", flush=True)
        continue
    energy = sum(x * x for x in cpu)
    if not energy or not any(gpu):
        raise RuntimeError(f"{name}: missing subsurface contribution")
    error = sum((x - y) ** 2 for x, y in zip(cpu, gpu)) / energy
    print(f"{name} CPU/SYCL relative squared error: {error:.6g}", flush=True)
    if error > 0.01:
        raise RuntimeError(f"{name}: CPU/SYCL subsurface images differ excessively")
