# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Every array the compact renderer holds on DWI step 15159 after a frame, by name, for
each reconstruction: the forest (the octree itself), the sampler's values, the empty
space grid, and what the march keeps."""

import os
import sys

import numpy as np
from compact import CompactForest
from render_bench import table, view_of
from sampler import CompactRenderer

import tack
import tack.dataset as td
from tack.lang.array import Array
from tack.rendering import corner_values

tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
MB = 1e6


def walk(obj, path, out, seen, depth=0):
    if depth > 8 or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, Array):
        buf = getattr(obj, "_buffer", None)
        if buf is not None:
            out.setdefault(buf.address, (buf.nbytes, path, obj.dtype))
        return
    if isinstance(obj, np.ndarray):
        out.setdefault(obj.__array_interface__["data"][0], (obj.nbytes, path, obj.dtype))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{path}.{k}" if isinstance(k, str) else f"{path}[{k!r}]", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tack", "compact", "sampler")):
        walk(vars(obj), path, out, seen, depth + 1)


S = os.environ.get("OCTREE_BENCH", os.path.expanduser("~/octree-bench"))
o = np.load(f"{S}/o15159.npz")
roots = td.rectilinear_grid(o["ax"], o["ay"], o["az"], dtype=tack.f32)
octree = td.OctreeDataSet(roots, o["tree"], o["level"].astype(np.int64), o["key"],
                          fields={"tev": o["tev"]}, _ordered=True)
del o
forest = CompactForest(octree, "tev")
c = corner_values(octree, "tev").numpy().reshape(-1, 8)[forest.order]
corners = tack.array(np.ascontiguousarray(c).reshape(-1), tack.f32)
del c
forest.order = None
size = (1920, 1080)
for mode in ("leaf", "corners", "coded"):
    r = CompactRenderer(forest, mode, corners if mode != "leaf" else None)
    lo, hi = r.range
    r.render(view_of(r.bounds, size), size, table(), lo, hi, unit_distance=4.0)
    found = {}
    walk(r, "renderer", found, set())
    rows = sorted(found.values(), key=lambda row: -row[0])
    total = sum(b for b, _, _ in rows)
    print(f"\n== {mode}: {total / MB:,.0f} MB, {total / forest.num_nodes:.2f} B/node", flush=True)
    for b, p, dt in rows:
        if b >= 1e5:
            print(f"  {b / MB:9,.1f} MB  {b / forest.num_nodes:6.2f} B/node  {dt!s:8} {p}")
    del r
