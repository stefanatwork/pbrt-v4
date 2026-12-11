#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

import argparse
from pathlib import Path
import struct
import subprocess

from sycl_test_utils import compare, read_pfm, render

parser = argparse.ArgumentParser()
parser.add_argument("pbrt", type=Path)
parser.add_argument("imgtool", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--optix", action="store_true")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

template = '''Film "gbuffer" "bool savefp16" [false]
    "string coordinatesystem" ["COORDINATES"]
    "integer xresolution" [32] "integer yresolution" [32]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [2]
CAMERA_TRANSFORM
Camera "perspective" "float fov" [40]
WorldBegin
LightSource "point" "point3 from" [-2 3 -3] "rgb I" [30 30 30]
AttributeBegin
Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]
Shape "sphere" "float radius" [1]
AttributeEnd
Material "diffuse" "rgb reflectance" [0.6 0.6 0.6]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-4 -1 -4  -4 -1 4  4 -1 4  4 -1 -4]
'''
static = "LookAt 0 1 -6  0 0 0  0 1 0"
animated = '''TransformTimes 0 1
ActiveTransform StartTime
LookAt 0 1 -6  0 0 0  0 1 0
ActiveTransform EndTime
LookAt 0.3 1 -6  0 0 0  0 1 0
ActiveTransform All'''
channels = ("R,G,B", "P.X,P.Y,P.Z", "N.X,N.Y,N.Z", "Ns.X,Ns.Y,Ns.Z",
            "Albedo.R,Albedo.G,Albedo.B", "u,v,dzdx", "u,v,dzdy",
            "Variance.R,Variance.G,Variance.B",
            "RelativeVariance.R,RelativeVariance.G,RelativeVariance.B")


def read_channels(image, group):
    pfm = image.with_name(f"{image.stem}-{group.replace(',', '-')}.pfm")
    result = subprocess.run(
        [str(args.imgtool.resolve()), "convert", "--channels", group,
         "--outfile", str(pfm), str(image)],
        capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"Channel extraction failed:\n{result.stdout}\n{result.stderr}")
    return read_pfm(pfm)


for coordinate in ("world", "camera"):
    name = f"gbuffer-{coordinate}"
    scene = args.output / f"sycl-film-{name}.pbrt"
    scene.write_text(template.replace("COORDINATES", coordinate).replace(
        "CAMERA_TRANSFORM", animated if coordinate == "camera" else static))
    cpu_image = render(args.pbrt, args.output, "sycl-film", name, scene,
                       "cpu", 32, 1, ".exr")
    reference = {group: read_channels(cpu_image, group) for group in channels}
    for backend in (["sycl", "optix"] if args.optix else ["sycl"]):
        for run in (1, 2):
            image = render(args.pbrt, args.output, "sycl-film", name, scene,
                           backend, 32, run, ".exr")
            for group in channels:
                compare(f"{name} CPU/{backend} {group}", reference[group],
                        read_channels(image, group), 0.001)

for film in ("rgb", "gbuffer"):
    name = f"coated-diffuse-{film}"
    scene = args.output / f"sycl-film-{name}.pbrt"
    text = template.replace("COORDINATES", "world").replace("CAMERA_TRANSFORM", static)
    if film == "rgb":
        text = text.replace('Film "gbuffer"', 'Film "rgb"').replace(
            '    "string coordinatesystem" ["world"]\n', "")
    text = text.replace('Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]',
                        'Material "coateddiffuse" "rgb reflectance" [0.7 0.4 0.2] '
                        '"float roughness" [0.2]')
    scene.write_text(text)
    cpu_image = render(args.pbrt, args.output, "sycl-film", name, scene,
                       "cpu", 32, 1, ".exr")
    gpu_image = render(args.pbrt, args.output, "sycl-film", name, scene,
                       "sycl", 32, 1, ".exr")
    groups = ("R,G,B", "Albedo.R,Albedo.G,Albedo.B") if film == "gbuffer" else ("R,G,B",)
    for group in groups:
        compare(f"{name} CPU/sycl {group}", read_channels(cpu_image, group),
                read_channels(gpu_image, group), 0.01)

normal_pfm = args.output / "sycl-film-normal.pfm"
normal_values = [value / 255 for y in range(3) for x in range(5)
                 for value in (80 + 20 * x, 75 + 40 * y, 235)]
normal_pfm.write_bytes(b"PF\n5 3\n-1.0\n" +
                       struct.pack(f"<{len(normal_values)}f", *normal_values))
normal_png = args.output / "sycl-film-normal.png"
normal_half = args.output / "sycl-film-normal-half.exr"
for target, extra in ((normal_png, []), (normal_half, ["--fp16"])):
    subprocess.run([str(args.imgtool.resolve()), "convert", *extra, "--outfile",
                    str(target), str(normal_pfm)], check=True, capture_output=True,
                   text=True)

normal_template = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [32] "integer yresolution" [32]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [2]
LookAt 0 0 -5  0 0 0  0 1 0
Camera "perspective" "float fov" [35]
WorldBegin
LightSource "point" "point3 from" [-2 3 -3] "rgb I" [30 30 30]
Material "coateddiffuse" "rgb reflectance" [0.7 0.4 0.2] "float roughness" [0.2]
    "string normalmap" ["NORMAL"]
Shape "trianglemesh" "integer indices" [0 1 2 2 1 3]
    "point3 P" [-2 -2 0  -2 2 0  2 -2 0  2 2 0]
    "point2 uv" [-0.3 -0.5  -0.3 2.5  2.3 -0.5  2.3 2.5]
'''
for name, normal in (("normal-rgb8", normal_png), ("normal-float", normal_pfm),
                     ("normal-half", normal_half)):
    scene = args.output / f"sycl-film-{name}.pbrt"
    scene.write_text(normal_template.replace("NORMAL", str(normal.resolve())))
    cpu_image = render(args.pbrt, args.output, "sycl-film", name, scene, "cpu", 32, 1)
    gpu_image = render(args.pbrt, args.output, "sycl-film", name, scene, "sycl", 32, 1)
    compare(f"{name} CPU/sycl", read_pfm(cpu_image), read_pfm(gpu_image), 0.02)
