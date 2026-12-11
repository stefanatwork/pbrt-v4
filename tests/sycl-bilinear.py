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
                    choices=("point", "area", "triangle-area", "subsurface",
                             "ply", "ply-area", "grouped", "triangle-groups",
                             "large-mesh"))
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

grid_size = 64
vertices = " ".join(
    f"{-1 + 2 * x / grid_size} {-1 + 2 * y / grid_size} "
    f"{0.02 if (x + y) % 2 else 0}"
    for y in range(grid_size + 1) for x in range(grid_size + 1))
indices = " ".join(
    f"{y * (grid_size + 1) + x} {y * (grid_size + 1) + x + 1} "
    f"{(y + 1) * (grid_size + 1) + x} {(y + 1) * (grid_size + 1) + x + 1}"
    for y in range(grid_size) for x in range(grid_size))
grouped = point + f'''Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]
Shape "bilinearmesh" "integer indices" [{indices}] "point3 P" [{vertices}]
'''
triangle_groups = point + "".join(
    f'''Material "diffuse" "rgb reflectance" [{0.2 + 0.07 * x} {0.2 + 0.07 * y} 0.3]
Shape "trianglemesh" "integer indices" [0 1 2]
    "point3 P" [{-1 + x * 0.25} {-1 + y * 0.25} 0
                {-0.77 + x * 0.25} {-1 + y * 0.25} 0
                {-1 + x * 0.25} {-0.77 + y * 0.25} 0]
'''
    for y in range(8) for x in range(8))
large_grid = 20
large_vertices = " ".join(
    f"{-1 + 2 * x / large_grid} {-1 + 2 * y / large_grid} 0"
    for y in range(large_grid + 1) for x in range(large_grid + 1))
large_indices = " ".join(
    f"{y * (large_grid + 1) + x} {y * (large_grid + 1) + x + 1} "
    f"{(y + 1) * (large_grid + 1) + x} "
    f"{y * (large_grid + 1) + x + 1} {(y + 1) * (large_grid + 1) + x + 1} "
    f"{(y + 1) * (large_grid + 1) + x}"
    for y in range(large_grid) for x in range(large_grid))
large_mesh = point + f'''Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]
Shape "trianglemesh" "integer indices" [{large_indices}] "point3 P" [{large_vertices}]
'''

for name, text, spp, threshold in (
    ("point", point + patches, 32, 0.001),
    ("area", area + patches, 32, 0.001),
    ("triangle-area", triangle_area + patches, 1024, 0.001),
    ("subsurface", point + subsurface, 1024, 0.01),
    ("grouped", grouped, 8, 0.001),
    ("triangle-groups", triangle_groups, 8, 0.001),
    ("large-mesh", large_mesh, 8, 0.001),
):
    if args.case and name not in args.case:
        continue
    scene = args.output / f"sycl-bilinear-{name}.pbrt"
    scene.write_text(camera + text)
    cpu = read_pfm(render(args.pbrt, args.output, "sycl-bilinear",
                         name, scene, "cpu", spp, 1))
    for backend in (["sycl", "optix"] if args.optix else ["sycl"]):
        for run in (1, 2):
            image = render(args.pbrt, args.output, "sycl-bilinear",
                           name, scene, backend, spp, run)
            if name == "grouped" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count(f"SYCL user geometry group: {grid_size ** 2} primitives") != 1:
                    raise RuntimeError("bilinear mesh was not grouped into one geometry")
            if name == "triangle-groups" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count("SYCL triangle geometry batch: 64 primitives") != 1:
                    raise RuntimeError("single-triangle meshes were not grouped")
            gpu = read_pfm(image)
            compare(f"{name} CPU/{backend}", cpu, gpu, threshold)

ply = args.output / "sycl-bilinear-mixed.ply"
ply.write_text('''ply
format ascii 1.0
element vertex 7
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
property int face_indices
end_header
-1 -1 0
1 -1 0.3
1 1 -0.3
-1 1 0.2
1.2 -1 0
2 -1 0
1.6 1 0
4 0 1 2 3 11
3 4 5 6 22
''')
ply_shape = f'Shape "plymesh" "string filename" ["{ply.resolve()}"]\n'
triangle_shape = '''Shape "trianglemesh"
    "integer indices" [4 5 6  0 1 2  0 2 3]
    "integer faceIndices" [22 11 11]
    "point3 P" [-1 -1 0  1 -1 0.3  1 1 -0.3  -1 1 0.2
                1.2 -1 0  2 -1 0  1.6 1 0]
'''
for name in ("ply", "ply-area"):
    if args.case and name not in args.case:
        continue
    if name == "ply":
        prefix = point + 'Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]\n'
        suffix = ""
    else:
        prefix = '''AttributeBegin
AreaLightSource "diffuse" "rgb L" [15 15 15] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0 0 0]
'''
        suffix = "AttributeEnd\n" + patches
    outputs = []
    for label, shape in (("ply", ply_shape), ("triangles", triangle_shape)):
        scene = args.output / f"sycl-bilinear-{name}-{label}.pbrt"
        scene.write_text(camera + prefix + shape + suffix)
        outputs.append(read_pfm(render(args.pbrt, args.output, "sycl-bilinear",
                                       f"{name}-{label}", scene, "sycl", 32, 1)))
    compare(f"{name} PLY/triangles", outputs[1], outputs[0], 1e-8)
