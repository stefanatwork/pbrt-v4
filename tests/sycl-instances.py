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
                    choices=("mixed", "medium", "subsurface", "triangle-metadata",
                             "user-groups", "instance-array", "many-instances",
                             "subsurface-array", "large-triangle-metadata",
                             "curves", "curve-hair", "curve-alpha", "curve-bent",
                             "curve-alpha-medium", "curve-textured-alpha",
                             "curve-alpha-instance", "curve-alpha-overlap",
                             "curve-near-ray", "curve-scaled"))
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
grouped_surface = '''ObjectBegin "object"
AttributeBegin
Translate -0.5 0 0
Material "diffuse" "rgb reflectance" [0.8 0.15 0.1]
Shape "sphere" "float radius" [0.45]
AttributeEnd
AttributeBegin
Translate 0.5 0 0
Material "diffuse" "rgb reflectance" [0.1 0.6 0.3]
Shape "sphere" "float radius" [0.4]
AttributeEnd
Material "diffuse" "rgb reflectance" [0.15 0.3 0.8]
Shape "bilinearmesh" "integer indices" [0 1 3 4  1 2 4 5]
    "point3 P" [-0.8 -0.8 0.4  0 -0.8 0.3  0.8 -0.8 0.4
                -0.8 0.8 0.4  0 0.8 0.2  0.8 0.8 0.4]
ObjectEnd
''' + instances + floor
instance_array = '''ObjectBegin "red"
Material "diffuse" "rgb reflectance" [0.8 0.1 0.1]
Shape "sphere" "float radius" [0.65]
ObjectEnd
ObjectBegin "blue"
Material "diffuse" "rgb reflectance" [0.1 0.2 0.8]
Shape "bilinearmesh" "integer indices" [0 1 2 3]
    "point3 P" [-0.6 -0.6 0  0.6 -0.6 0.1  -0.6 0.6 0.1  0.6 0.6 -0.1]
ObjectEnd
AttributeBegin
Translate -1 0 -0.5
Rotate 24 0 1 0
ObjectInstance "red"
AttributeEnd
AttributeBegin
Translate 1 0 -0.5
Scale 0.8 1.1 0.7
ObjectInstance "red"
AttributeEnd
AttributeBegin
Translate -1 0 0.7
Rotate 20 1 0 0
ObjectInstance "blue"
AttributeEnd
AttributeBegin
Translate 1 0 0.7
Rotate -25 0 1 0
ObjectInstance "blue"
AttributeEnd
''' + floor
many_instances = '''ObjectBegin "small"
Material "diffuse" "rgb reflectance" [0.7 0.4 0.2]
Shape "sphere" "float radius" [0.1]
ObjectEnd
''' + "".join(
    f'AttributeBegin\nTranslate {0.24 * x - 1.8} {0.24 * y - 1.8} 0\n'
    'ObjectInstance "small"\nAttributeEnd\n'
    for y in range(16) for x in range(16))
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
subsurface_array = '''ObjectBegin "object"
Material "subsurface" "rgb sigma_a" [0.1 0.1 0.1]
    "rgb sigma_s" [1 1 1] "float eta" [1]
''' + sphere + '''ObjectEnd
AttributeBegin
Translate -0.8 0 0
Scale 0.6 0.8 0.6
ObjectInstance "object"
AttributeEnd
AttributeBegin
Translate 0.8 0 0.2
Scale 0.6 0.8 0.6
ObjectInstance "object"
AttributeEnd
'''
subsurface_direct = '''Material "subsurface" "rgb sigma_a" [0.1 0.1 0.1]
    "rgb sigma_s" [1 1 1] "float eta" [1]
AttributeBegin
Translate -0.8 0 0
Scale 0.6 0.8 0.6
''' + sphere + '''AttributeEnd
AttributeBegin
Translate 0.8 0 0.2
Scale 0.6 0.8 0.6
''' + sphere + 'AttributeEnd\n'
triangle_metadata = '''
MakeNamedMedium "clear" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
AttributeBegin
AreaLightSource "diffuse" "rgb L" [15 14 13] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0.5 0.5 0.5]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-1 3 -2  1 3 -2  1 3 1  -1 3 1]
AttributeEnd
AttributeBegin
MediumInterface "clear" ""
Material "interface"
Shape "trianglemesh"
    "integer indices" [0 2 1 0 3 2 4 5 6 4 6 7 0 1 5 0 5 4
                       1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7]
    "point3 P" [-2 -2 -1  2 -2 -1  2 2 -1  -2 2 -1
                -2 -2 1  2 -2 1  2 2 1  -2 2 1]
AttributeEnd
''' + floor


def subdivided_mesh(points, indices, levels):
    points = list(points)
    triangles = [tuple(indices[i:i + 3]) for i in range(0, len(indices), 3)]
    for _ in range(levels):
        refined = []
        for a, b, c in triangles:
            mids = []
            for u, v in ((a, b), (b, c), (c, a)):
                mids.append(len(points))
                points.append(tuple((x + y) / 2 for x, y in zip(points[u], points[v])))
            ab, bc, ca = mids
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        triangles = refined
    p = " ".join(str(x) for point in points for x in point)
    idx = " ".join(str(x) for tri in triangles for x in tri)
    return f'Shape "trianglemesh" "integer indices" [{idx}] "point3 P" [{p}]\n'


large_light = subdivided_mesh(
    [(-1, 3, -2), (1, 3, -2), (1, 3, 1), (-1, 3, 1)], [0, 1, 2, 0, 2, 3], 4)
large_boundary = subdivided_mesh(
    [(-2, -2, -1), (2, -2, -1), (2, 2, -1), (-2, 2, -1),
     (-2, -2, 1), (2, -2, 1), (2, 2, 1), (-2, 2, 1)],
    [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
     1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7], 3)
large_triangle_metadata = '''
MakeNamedMedium "clear" "string type" ["homogeneous"]
    "rgb sigma_a" [0 0 0] "rgb sigma_s" [0 0 0]
AttributeBegin
AreaLightSource "diffuse" "rgb L" [15 14 13] "bool twosided" [true]
Material "diffuse" "rgb reflectance" [0.5 0.5 0.5]
''' + large_light + '''AttributeEnd
AttributeBegin
MediumInterface "clear" ""
Material "interface"
''' + large_boundary + 'AttributeEnd\n' + floor

curve_shapes = '''
AttributeBegin
Translate -0.75 0 0
Material "diffuse" "rgb reflectance" [0.8 0.15 0.1]
Shape "curve" "string type" ["flat"] "float width" [0.45]
    "integer splitdepth" [1]
    "point3 P" [0 -1 0  0 -0.33 0  0 0.33 0  0 1 0]
AttributeEnd
AttributeBegin
Translate 0 0 0
Material "diffuse" "rgb reflectance" [0.1 0.7 0.2]
Shape "curve" "string type" ["cylinder"] "float width" [0.45]
    "integer splitdepth" [1]
    "point3 P" [0 -1 0  0 -0.33 0  0 0.33 0  0 1 0]
AttributeEnd
AttributeBegin
Translate 0.75 0 0
Material "diffuse" "rgb reflectance" [0.1 0.2 0.8]
Shape "curve" "string type" ["ribbon"] "float width" [0.45]
    "normal N" [0 0 -1  0 0 -1] "integer splitdepth" [1]
    "point3 P" [0 -1 0  0 -0.33 0  0 0.33 0  0 1 0]
AttributeEnd
'''
curve_instances = 'ObjectBegin "curves"\n' + curve_shapes + '''ObjectEnd
AttributeBegin
Translate -0.8 0 0
Scale 0.65 0.8 0.8
ObjectInstance "curves"
AttributeEnd
AttributeBegin
Translate 0.8 0 0.2
Rotate 12 0 1 0
Scale 0.65 0.8 0.8
ObjectInstance "curves"
AttributeEnd
''' + floor
curve_hair = '''
Material "hair" "float eumelanin" [1.3] "float beta_m" [0.3]
    "float beta_n" [0.3]
Shape "curve" "string type" ["cylinder"] "float width" [0.8]
    "integer splitdepth" [1]
    "point3 P" [0 -1 0  0 -0.33 0  0 0.33 0  0 1 0]
''' + floor
curve_bent = '''
Material "hair" "float eumelanin" [1.3] "float beta_m" [0.35]
    "float beta_n" [0.3]
Shape "curve" "string type" ["cylinder"] "float width0" [0.15] "float width1" [0.65]
    "integer splitdepth" [2]
    "point3 P" [-0.5 -1 0  0.8 -0.5 0.2  -0.8 0.5 -0.2  0.5 1 0]
''' + floor
curve_scaled = '''
AttributeBegin
Scale 7 7 7
Material "hair" "float eumelanin" [1.3] "float beta_m" [0.3]
Shape "curve" "string type" ["cylinder"] "float width" [0.1]
    "integer splitdepth" [1]
    "point3 P" [0 -0.15 0  0 -0.05 0  0 0.05 0  0 0.15 0]
AttributeEnd
''' + floor
transparent_curve = '''
AttributeBegin
Translate 0 0 -0.5
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "curve" "string type" ["flat"] "float width" [1.4]
    "float alpha" [0] "integer splitdepth" [1]
    "point3 P" [0 -1.2 0  0 -0.4 0  0 0.4 0  0 1.2 0]
AttributeEnd
'''
curve_alpha = curve_instances + transparent_curve
curve_alpha_instance = curve_instances.replace("ObjectEnd", transparent_curve + "ObjectEnd", 1)
curve_textured_alpha = '''
Texture "curve-mask" "float" "checkerboard" "float uscale" [4] "float vscale" [2]
''' + curve_alpha.replace('"float alpha" [0]', '"texture alpha" ["curve-mask"]')
curve_alpha_overlap = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [64] "integer yresolution" [64]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [1]
LookAt 0 0 -6  0 0 0  0 1 0
Camera "perspective" "float fov" [40]
WorldBegin
LightSource "point" "point3 from" [-2 2 -3] "rgb I" [30 30 30]
Texture "curve-mask" "float" "checkerboard" "float uscale" [4] "float vscale" [2]
Material "diffuse" "rgb reflectance" [0.7 0.7 0.7]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [-4 -4 0  4 -4 0  4 4 0  -4 4 0]
AttributeBegin
Translate -1 1 -1.5
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "curve" "string type" ["flat"] "float width" [1]
    "texture alpha" ["curve-mask"] "integer splitdepth" [1]
    "point3 P" [0 -1.2 0  0 -0.4 0  0 0.4 0  0 1.2 0]
AttributeEnd
'''
curve_near_ray = '''Film "rgb" "bool savefp16" [false]
    "integer xresolution" [1] "integer yresolution" [1]
Sampler "halton"
Integrator "volpath" "integer maxdepth" [0]
LookAt 0.267284811 -0.40405321 -0.13039827  -2 3 -3  0 1 0
Camera "perspective" "float fov" [1]
WorldBegin
LightSource "infinite" "rgb L" [1 1 1]
Material "diffuse" "rgb reflectance" [0 0 0]
Translate 0 0 -0.5
Shape "curve" "string type" ["flat"] "float width" [1.4]
    "integer splitdepth" [1]
    "point3 P" [0 -1.2 0  0 -0.4 0  0 0.4 0  0 1.2 0]
'''

for name, text, spp, threshold in (
    ("mixed", surface, 32, 0.001),
    ("medium", boundary + surface, 32, 0.001),
    ("triangle-metadata", triangle_metadata, 32, 0.001),
    ("large-triangle-metadata", large_triangle_metadata, 32, 0.001),
    ("user-groups", grouped_surface, 32, 0.001),
    ("instance-array", instance_array, 32, 0.001),
    ("many-instances", many_instances, 8, 0.001),
    ("curves", curve_instances, 32, 0.01),
    ("curve-hair", curve_hair, 32, 0.01),
    ("curve-bent", curve_bent, 32, 0.05),
    ("curve-scaled", curve_scaled, 32, 0.01),
    ("curve-alpha", curve_alpha, 32, 0.01),
    ("curve-alpha-medium", boundary + curve_alpha, 32, 0.02),
    ("curve-textured-alpha", curve_textured_alpha, 32, 0.005),
    ("curve-alpha-instance", curve_alpha_instance, 32, 0.01),
    ("curve-alpha-overlap", curve_alpha_overlap, 1, 0.000001),
    ("curve-near-ray", curve_near_ray, 1, 0.000001),
    ("subsurface-array", subsurface_array, 32, 0.02),
    ("subsurface", subsurface, 1024, 0.01),
):
    if args.case and name not in args.case:
        continue
    scene = args.output / f"sycl-instances-{name}.pbrt"
    scene.write_text(text if name in ("curve-alpha-overlap", "curve-near-ray")
                     else camera + text)
    extra_args = ("--disable-pixel-jitter",) if name == "curve-near-ray" else ()
    if name == "subsurface-array":
        reference_scene = args.output / "sycl-instances-subsurface-direct.pbrt"
        reference_scene.write_text(camera + subsurface_direct)
        reference = read_pfm(render(args.pbrt, args.output, "sycl-instances",
                                    "subsurface-direct", reference_scene, "sycl", spp, 1))
        reference_name = "direct SYCL"
    else:
        reference = read_pfm(render(args.pbrt, args.output, "sycl-instances",
                                     name, scene, "cpu", spp, 1, extra_args=extra_args))
        reference_name = "CPU"
    for backend in (["sycl", "optix"] if args.optix else ["sycl"]):
        for run in (1, 2):
            image = render(args.pbrt, args.output, "sycl-instances",
                           name, scene, backend, spp, run, extra_args=extra_args)
            if name == "user-groups" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count("SYCL user geometry group: 4 primitives") != 1:
                    raise RuntimeError("instanced user primitives were not grouped")
                if log.count("SYCL instance array: 2 instances, 1 child scenes") != 1:
                    raise RuntimeError("instances were not grouped")
            if name == "instance-array" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count("SYCL instance array: 4 instances, 2 child scenes") != 1:
                    raise RuntimeError("instances of different scenes were not grouped")
            if name == "many-instances" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count("SYCL instance array: 256 instances, 1 child scenes") != 1:
                    raise RuntimeError("large instance set was not grouped")
            if name == "curves" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if (log.count("SYCL curve geometry group: 4 primitives") != 1 or
                        log.count("SYCL curve geometry group: 2 primitives") != 1 or
                        log.count("SYCL instance array: 2 instances, 1 child scenes") != 1):
                    raise RuntimeError("curve segments or instances were not grouped")
            if name == "subsurface-array" and backend == "sycl":
                log = image.with_suffix(".log").read_text()
                if log.count("SYCL instance array: 2 instances, 1 child scenes") != 1:
                    raise RuntimeError("subsurface instances were not grouped")
            gpu = read_pfm(image)
            if (name in ("curve-alpha", "curve-alpha-medium", "curve-alpha-instance")
                    and backend == "sycl" and run == 1):
                reference_scene = args.output / f"sycl-instances-{name}-unmasked.pbrt"
                reference_scene.write_text(camera +
                                           (boundary if name == "curve-alpha-medium" else "") +
                                           curve_instances)
                unmasked = read_pfm(render(args.pbrt, args.output, "sycl-instances",
                                           name + "-unmasked", reference_scene,
                                           "sycl", spp, 1))
                compare("transparent curve / absent curve", unmasked, gpu, 0.00001)
            if name == "curve-near-ray":
                if max(map(abs, reference)) > threshold or max(map(abs, gpu)) > threshold:
                    raise RuntimeError(f"{name}: nearby curve was missed")
            elif name == "subsurface-array":
                # Direct and instanced shapes take different noisy paths at 32 spp.
                def blocks(values):
                    return [sum(values[(y * 32 + x) * 3 + c]
                                for y in range(j, j + 4)
                                for x in range(i, i + 4) for c in range(3))
                            for j in range(0, 32, 4) for i in range(0, 32, 4)]
                compare(f"{name} {reference_name}/{backend} 4x4 blocks",
                        blocks(reference), blocks(gpu), threshold)
            else:
                compare(f"{name} {reference_name}/{backend}", reference, gpu, threshold)
