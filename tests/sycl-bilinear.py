#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import argparse
from pathlib import Path

from sycl_test_utils import compare, read_pfm, render

parser = argparse.ArgumentParser()
parser.add_argument("pbrt", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--optix", action="store_true")
parser.add_argument("--case", action="append",
                    choices=("point", "area", "triangle-area", "subsurface"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

camera = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [32] "integer yresolution" [32]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [3]
LookAt 0 0 -5  0 0 0  0 1 0
Camera "perspective" "float fov" [40]
WorldBegin
'''
point = 'LightSource "point" "point3 from" [-2 3 -3] "rgb I" [30 30 30]\n'
patches = '''Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]
Shape "bilinearmesh" "integer indices" [0 1 2 3]
    "point3 P" [-1 -1 0  1 -1 0.2  -1 1 0.1  1 1 -0.3]
Material "diffuse" "rgb reflectance" [0.6 0.6 0.6]
Shape "bilinearmesh" "integer indices" [0 1 2 3]
    "point3 P" [-4 -1 -4  -4 -1 4  4 -1 -4  4 -1 4]
'''
area = '''AttributeBegin
AreaLightSource "diffuse" "rgb L" [15 15 15] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "bilinearmesh" "integer indices" [0 1 2 3]
    "point3 P" [-1 2 -2  0 2 -2  -1 2 -1  0 2 -1]
AttributeEnd
'''
triangle_area = '''AttributeBegin
AreaLightSource "diffuse" "rgb L" [15000 15000 15000] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "trianglemesh" "integer indices" [0 1 2]
    "point3 P" [-0.51 2 -1.51  -0.49 2 -1.51  -0.5 2 -1.49]
AttributeEnd
'''
subsurface = '''Material "subsurface" "rgb sigma_a" [0.1 0.1 0.1]
    "rgb sigma_s" [1 1 1] "float eta" [1]
Shape "bilinearmesh"
    "point3 P" [-0.75 -0.75 -0.75  0.75 -0.75 -0.75
                 0.75 0.75 -0.75  -0.75 0.75 -0.75
                -0.75 -0.75 0.75  0.75 -0.75 0.75
                 0.75 0.75 0.75  -0.75 0.75 0.75]
    "integer indices" [0 3 1 2  4 5 7 6  0 1 4 5
                       1 2 5 6  2 3 6 7  3 0 7 4]
'''

for name, text, spp, threshold in (
    ("point", point + patches, 32, 0.001),
    ("area", area + patches, 32, 0.001),
    ("triangle-area", triangle_area + patches, 1024, 0.001),
    ("subsurface", point + subsurface, 1024, 0.01),
):
    if args.case and name not in args.case:
        continue
    scene = args.output / f"sycl-bilinear-{name}.pbrt"
    scene.write_text(camera + text)
    cpu = read_pfm(render(args.pbrt, args.output, "sycl-bilinear",
                         name, scene, "cpu", spp, 1))
    for backend in (["sycl", "optix"] if args.optix else ["sycl"]):
        for run in (1, 2):
            gpu = read_pfm(render(args.pbrt, args.output, "sycl-bilinear",
                                 name, scene, backend, spp, run))
            compare(f"{name} CPU/{backend}", cpu, gpu, threshold)
