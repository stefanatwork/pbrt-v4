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
parser.add_argument("--case", action="append", choices=("mixed", "medium", "subsurface"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

camera = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [32] "integer yresolution" [32]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [3]
LookAt 0 1 -6  0 0 0  0 1 0
Camera "perspective" "float fov" [40]
WorldBegin
LightSource "point" "point3 from" [-2 3 -3] "rgb I" [30 30 30]
'''
sphere = 'Shape "sphere" "float radius" [1]\n'
diffuse = 'Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]\n'
floor = '''Material "diffuse" "rgb reflectance" [0.6 0.6 0.6]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-4 -1 -4  -4 -1 4  4 -1 4  4 -1 -4]
'''
instances = '''
AttributeBegin
Translate -0.8 0 0.4
Rotate 23 0 1 0
Scale 0.65 1 0.8
ObjectInstance "object"
AttributeEnd
AttributeBegin
Translate 0.9 -0.35 -0.3
Rotate -17 1 0 0
Scale 0.6 0.65 0.5
ObjectInstance "object"
AttributeEnd
'''
mixed = diffuse + sphere + '''
Shape "trianglemesh" "integer indices" [0 1 2]
    "point3 P" [-0.8 0 0  0.8 0 0  0 1.4 0]
'''
surface = 'ObjectBegin "object"\n' + mixed + 'ObjectEnd\n' + instances + floor
boundary = '''
MakeNamedMedium "clear" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
ObjectBegin "boundary"
MediumInterface "clear" ""
Material "interface"
Shape "sphere" "float radius" [1.4]
ObjectEnd
AttributeBegin
Translate 0.1 0.2 -0.1
Rotate 31 0 1 0
Scale 1.2 1 0.9
ObjectInstance "boundary"
AttributeEnd
'''
subsurface = '''ObjectBegin "object"
Material "subsurface" "rgb sigma_a" [0.1 0.1 0.1]
    "rgb sigma_s" [1 1 1] "float eta" [1]
''' + sphere + '''ObjectEnd
Translate 0.15 0.1 0.2
Rotate 27 0 1 0
Scale 1.1 0.9 1
ObjectInstance "object"
'''


for name, text, spp, threshold in (
    ("mixed", surface, 32, 0.001),
    ("medium", boundary + surface, 32, 0.001),
    ("subsurface", subsurface, 1024, 0.01),
):
    if args.case and name not in args.case:
        continue
    scene = args.output / f"sycl-instances-{name}.pbrt"
    scene.write_text(camera + text)
    cpu = read_pfm(render(args.pbrt, args.output, "sycl-instances",
                         name, scene, "cpu", spp, 1))
    for backend in (["sycl", "optix"] if args.optix else ["sycl"]):
        for run in (1, 2):
            gpu = read_pfm(render(args.pbrt, args.output, "sycl-instances",
                                 name, scene, backend, spp, run))
            compare(f"{name} CPU/{backend}", cpu, gpu, threshold)
