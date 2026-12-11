#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import math
from pathlib import Path
import struct
import sys
import zlib

from sycl_test_utils import render as render_timed

pbrt, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data))


mask = output / "sycl-alpha-mask.png"
header = struct.pack(">IIBBBBB", 16, 16, 8, 0, 0, 0, 0)
payload = b"".join(b"\0" + bytes(0 if x < 8 else 255 for x in range(16))
                   for _ in range(16))
mask.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                 chunk(b"IDAT", zlib.compress(payload)) + chunk(b"IEND", b""))

camera = '''
Film "rgb" "bool savefp16" [false] "integer xresolution" [64] "integer yresolution" [64]
Sampler "halton" "integer pixelsamples" [32]
Integrator "volpath" "integer maxdepth" [1]
LookAt 0 0 -4  0 0 0  0 1 0
Camera "perspective" "float fov" [35]
WorldBegin
'''
texture = f'''
Texture "mask" "float" "imagemap" "string filename" ["{mask}"]
    "string filter" ["point"] "string encoding" ["linear"]
'''
quad = '''
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-3 -3 0  3 -3 0  3 3 0  -3 3 0]
    "point2 uv" [0 0  1 0  1 1  0 1]
'''
black = 'Material "diffuse" "rgb reflectance" [0 0 0]\n'
sky = 'LightSource "infinite" "rgb L" [1 1 1]\n'
masked_quad = quad + '    "texture alpha" ["mask"]\n'
instance = f'''
ObjectBegin "cutout"
{black}{masked_quad}
ObjectEnd
Translate 0.2 0.1 0.3
Rotate 17 0 0 1
Scale 1.1 0.8 1
ObjectInstance "cutout"
'''
instance_array = f'''
ObjectBegin "cutout"
{black}{masked_quad}
ObjectEnd
AttributeBegin
Translate -0.5 0 0
ObjectInstance "cutout"
AttributeEnd
AttributeBegin
Translate 0.5 0 0.3
Rotate 17 0 0 1
ObjectInstance "cutout"
AttributeEnd
'''
receiver = '''
LightSource "point" "point3 from" [-2 3 -2] "rgb I" [30 30 30]
Material "diffuse" "rgb reflectance" [0.5 0.5 0.5]
''' + quad
blocker = '''
AttributeBegin
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-4 1 -4  4 1 -4  4 1 1  -4 1 1]
    "point2 uv" [0 0  1 0  1 1  0 1]
    "texture alpha" ["mask"]
AttributeEnd
'''
medium = '''
MakeNamedMedium "clear" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
'''


def render(name, scene_text, backend):
    scene = output / f"sycl-alpha-{name}.pbrt"
    scene.write_text(scene_text)
    image = render_timed(pbrt, output, "sycl-alpha", name, scene, backend, 32, 1)
    if name == "instance-array" and backend == "sycl":
        log = image.with_suffix(".log").read_text()
        if log.count("SYCL instance array: 2 instances, 1 child scenes") != 1:
            raise RuntimeError("alpha-masked instances were not grouped")
    magic, dimensions, scale, data = image.read_bytes().split(b"\n", 3)
    width, height = map(int, dimensions.split())
    if magic != b"PF" or len(data) != width * height * 3 * 4:
        raise RuntimeError(f"{name}: invalid RGB PFM")
    values = struct.unpack(("<" if float(scale) < 0 else ">") +
                           f"{width * height * 3}f", data)
    if not all(map(math.isfinite, values)):
        raise RuntimeError(f"{name}: nonfinite pixels")
    return values


for name, text in (
    ("triangle", camera + texture + sky + black + masked_quad),
    ("instance", camera + texture + sky + instance),
    ("instance-array", camera + texture + sky + instance_array),
    ("shadow", camera + texture + receiver + blocker),
    ("shadow-medium", camera + medium + texture +
     'MediumInterface "clear" ""\n' + receiver + blocker),
    ("sphere", camera + texture + sky + black +
     'Shape "sphere" "float radius" [0.9] "texture alpha" ["mask"]\n'),
    ("sphere-back", camera + texture +
     f'Texture "back" "float" "imagemap" "string filename" ["{mask}"] '
     '"string filter" ["point"] "string encoding" ["linear"] "float uscale" [-1]\n' +
     sky + black + 'Shape "sphere" "float radius" [0.9] "texture alpha" ["back"]\n'),
    ("sphere-instance", camera + texture + sky +
     'ObjectBegin "cutout"\n' + black +
     'Shape "sphere" "float radius" [0.9] "texture alpha" ["mask"]\nObjectEnd\n'
     'Translate 0.1 0.1 0.2\nRotate 37 0 1 0\nScale 0.8 1.1 1\n'
     'ObjectInstance "cutout"\n'),
    ("bilinear", camera + texture + sky + black +
     'Shape "bilinearmesh" "integer indices" [0 1 2 3] '
     '"point3 P" [-3 -3 0  3 -3 0  -3 3 0  3 3 0] '
     '"texture alpha" ["mask"]\n'),
    ("mixed-user-group", camera + texture + sky + '''
AttributeBegin
Translate -0.5 0 0
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "sphere" "float radius" [0.65] "texture alpha" ["mask"]
AttributeEnd
AttributeBegin
Translate 0.5 0 0.4
Material "diffuse" "rgb reflectance" [0.4 0.1 0.1]
Shape "sphere" "float radius" [0.6]
AttributeEnd
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "bilinearmesh" "integer indices" [0 1 2 3]
    "point3 P" [-1.5 -1 0.8  0 -1 0.8  -1.5 1 0.8  0 1 0.8]
    "texture alpha" ["mask"]
'''),
    ("sphere-shadow", camera + texture + receiver + '''
AttributeBegin
Translate -1 1.4 -1
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "sphere" "float radius" [0.8] "texture alpha" ["mask"]
AttributeEnd
'''),
    ("sphere-shadow-medium", camera + medium + texture +
     'MediumInterface "clear" ""\n' + receiver + '''
AttributeBegin
Translate -1 1.4 -1
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "sphere" "float radius" [0.8] "texture alpha" ["mask"]
AttributeEnd
'''),
):
    cpu = render(name, text, "cpu")
    gpu = render(name, text, "sycl")
    energy = sum(x * x for x in cpu)
    if not energy:
        raise RuntimeError(f"{name}: blank reference")
    error = sum((x - y) ** 2 for x, y in zip(cpu, gpu)) / energy
    print(f"{name}: CPU/SYCL relative squared error {error:.6g}", flush=True)
    if error > 0.001:
        raise RuntimeError(f"{name}: alpha-masked CPU/SYCL images differ")

reference = render("unobstructed", camera + sky, "sycl")
reference_mean = sum(reference) / len(reference)
for alpha, expected in ((0, 1), (1, 0), (0.5, 0.5)):
    values = render(f"constant-{alpha}", camera + sky + black + quad +
                    f'    "float alpha" [{alpha}]\n', "sycl")
    fraction = (sum(values) / len(values)) / reference_mean
    print(f"constant alpha {alpha}: transmitted fraction {fraction:.6g}", flush=True)
    if abs(fraction - expected) > 0.03:
        raise RuntimeError(f"Incorrect transmission for alpha {alpha}")
