#!/usr/bin/env python3
# pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
# The pbrt source code is licensed under the Apache License, Version 2.0.
# SPDX: Apache-2.0

from datetime import datetime, timezone
import json
import hashlib
import math
import os
import re
import struct
import subprocess
import time


def render(pbrt, output, suite, name, scene, backend, spp, run, extension=".pfm",
           extra_args=(), env=None):
    timestamp = datetime.now(timezone.utc)
    stamp = timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    stem = output / f"{suite}-{name}-{backend}-{run}-{stamp}"
    image = stem.with_suffix(extension)
    command = [str(pbrt.resolve()), "--nthreads", "8", "--spp", str(spp),
               "--seed", "17", "--quiet", "--log-level", "verbose",
               "--outfile", str(image)]
    command += (["--wavefront"] if backend == "cpu" else
                ["--gpu", "--gpu-backend", backend, "--gpu-device", "0"])
    command += list(extra_args)
    start = time.perf_counter()
    result = subprocess.run(command + [str(scene)], capture_output=True, text=True,
                            timeout=1800,
                            env=None if env is None else {**os.environ, **env})
    wall = time.perf_counter() - start
    log = result.stdout + result.stderr
    stem.with_suffix(".log").write_text(log)
    match = re.search(r"Total rendering time: ([0-9.]+) s", log)
    record = {
        "timestamp": timestamp.isoformat(),
        "command": command + [str(scene)],
        "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
        "case": name, "backend": backend, "run": run, "spp": spp,
        "process_wall_seconds": wall,
        "render_seconds": float(match[1]) if match else None,
        "returncode": result.returncode,
        "log": str(stem.with_suffix(".log")),
        "timing_scope": "diagnostic; first run may include cold compilation",
        "environment_overrides": env or {},
    }
    with (output / f"{suite}-timings.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"{name} {backend} run {run}: {wall:.3f}s wall, "
          f"{record['render_seconds']}s render", flush=True)
    if result.returncode:
        raise RuntimeError(f"{name} {backend} exited {result.returncode}:\n{log}")
    return image


def read_pfm(image):
    magic, dimensions, scale, data = image.read_bytes().split(b"\n", 3)
    width, height = map(int, dimensions.split())
    if magic != b"PF" or len(data) != width * height * 3 * 4:
        raise RuntimeError(f"{image}: invalid RGB PFM")
    values = struct.unpack(("<" if float(scale) < 0 else ">") +
                           f"{width * height * 3}f", data)
    if not all(map(math.isfinite, values)):
        raise RuntimeError(f"{image}: nonfinite pixels")
    return values


def compare(name, reference, candidate, threshold):
    if len(reference) != len(candidate):
        raise RuntimeError(f"{name}: mismatched image dimensions")
    energy = sum(x * x for x in reference)
    if not energy:
        raise RuntimeError(f"{name}: blank reference")
    error = sum((x - y) ** 2 for x, y in zip(reference, candidate)) / energy
    print(f"{name} relative squared error: {error:.6g}", flush=True)
    if error > threshold:
        raise RuntimeError(f"{name}: images differ")
    return error
