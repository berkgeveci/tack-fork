# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""OctreeRenderer against CompactRenderer: the same picture (random octrees, ``check``),
and on Deep Water Impact step 15159 (``dwi``) the time a frame and what each holds.
Usage: render_bench.py DEVICE check|dwi"""

import os
import json
import sys
import time

import numpy as np
from compact import CompactForest
from sampler import CompactRenderer

import tack
from tack.lang.array import Array
from tack.rendering import OctreeRenderer, corner_values, perspective

device, what = sys.argv[1], sys.argv[2]
tack.set_default_device(device)
GB = 2.0 ** 30


def held(obj, seen=None, depth=0):
    """Bytes of every array reachable from ``obj`` (deduplicated by address)."""
    seen = {} if seen is None else seen
    if depth > 8 or id(obj) in seen:
        return seen
    seen[id(obj)] = None
    if isinstance(obj, Array):
        comps = getattr(obj, "components", None)
        for a in comps or []:
            held(a, seen, depth + 1)
        buf = getattr(obj, "_buffer", None)
        if buf is not None and not comps:
            seen[("array", buf.address)] = buf.nbytes
        return seen
    if isinstance(obj, np.ndarray):
        seen[("numpy", obj.__array_interface__["data"][0])] = obj.nbytes
        return seen
    if isinstance(obj, dict):
        for v in obj.values():
            held(v, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            held(v, seen, depth + 1)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tack", "compact", "sampler")):
        held(vars(obj), seen, depth + 1)
    return seen


def total(seen, exclude=()):
    return sum(v for k, v in seen.items() if isinstance(k, tuple) and k not in exclude and v)


def table():
    xs = np.linspace(0, 1, 256)
    t = np.zeros((256, 4), np.float32)
    for c, pts in enumerate([((0, .2), (.1, .8), (.4, 1.), (1, 1.)), ((0, 0), (.1, .1), (.4, .6), (1, 1.)),
                             ((0, .3), (.1, .1), (.4, .1), (1, .8))]):
        t[:, c] = np.interp(xs, [p[0] for p in pts], [p[1] for p in pts])
    t[:, 3] = np.interp(xs, [0, .05, .3, 1], [0, .05, .4, .9])
    return t


def view_of(bounds, size):
    lo, hi = np.asarray(bounds[0::2]), np.asarray(bounds[1::2])
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    d = np.array([1, -1.2, 0.8])
    d /= np.linalg.norm(d)
    return perspective(tuple(centre + d * 1.6 * span), tuple(centre), (0, 0, 1), 40.0,
                       size[0] / size[1], 0.1 * span, 4 * span)


def pair(octree, field, mode):
    today = OctreeRenderer(octree, field, "corners" if mode == "coded" else mode)
    forest = CompactForest(octree, field)
    corners = None
    if mode in ("corners", "coded"):
        c = corner_values(octree, field).numpy().reshape(-1, 8)[forest.order]
        corners = tack.array(np.ascontiguousarray(c).reshape(-1), tack.f32)
    compact = CompactRenderer(forest, mode, corners, value_range=today.range)
    return today, compact, forest


def check():
    sys.path.insert(0, ".")
    from check import random_octree

    size = (320, 200)
    for dims, depth, seed in [((5, 4, 4), 5, 7), ((9, 9, 9), 7, 3)]:
        octree = random_octree(dims, depth, seed)
        for mode in ("leaf", "corners", "coded", "tents"):
            today, compact, _ = pair(octree, "phi", mode)
            view = view_of(today.bounds, size)
            lo, hi = today.range
            for divide in (-1, 3):
                a = today.render(view, size, table(), lo, hi, divide=divide)
                b = compact.render(view, size, table(), lo, hi, divide=divide)
                print(f"{dims} {mode} divide {divide}: same bits {np.array_equal(a, b)}, "
                      f"max diff {np.abs(a - b).max():.2e}, alpha {a[..., 3].mean():.4f}", flush=True)


def dwi():
    import tack.dataset as td

    S = os.environ.get("OCTREE_BENCH", os.path.expanduser("~/octree-bench"))
    o = np.load(f"{S}/o15159.npz")
    roots = td.rectilinear_grid(o["ax"], o["ay"], o["az"], dtype=tack.f32)
    octree = td.OctreeDataSet(roots, o["tree"], o["level"].astype(np.int64), o["key"],
                              fields={"tev": o["tev"]}, _ordered=True)
    del o
    base = held(octree)
    size = (1920, 1080)
    results = {"device": device, "nodes": octree.num_nodes}
    for mode in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("leaf", "corners", "coded", "tents")):
        t = time.perf_counter()
        today = OctreeRenderer(octree, "tev", "corners" if mode == "coded" else mode)
        tack.sync()
        made_today = time.perf_counter() - t
        t = time.perf_counter()
        forest = CompactForest(octree, "tev")
        t_forest = time.perf_counter() - t
        corners = None
        t = time.perf_counter()
        if mode in ("corners", "coded"):
            c = today.sampler.corners.numpy().reshape(-1, 8)[forest.order]
            corners = tack.array(np.ascontiguousarray(c).reshape(-1), tack.f32)
            del c
        forest.order = None                 # the checks' map to today's order, not the renderer's
        compact = CompactRenderer(forest, mode, corners, value_range=today.range)
        tack.sync()
        made_compact = time.perf_counter() - t
        view = view_of(today.bounds, size)
        lo, hi = today.range
        row = {"made_s": {"today": made_today, "compact forest (host lexsort)": t_forest,
                          "compact renderer": made_compact}}
        for divide in (3, -1):
            times = {}
            pictures = {}
            for name, r in (("today", today), ("compact", compact)):
                r.render(view, size, table(), lo, hi, divide=divide, unit_distance=4.0)
                best = []
                for _ in range(3):
                    t = time.perf_counter()
                    pictures[name] = r.render(view, size, table(), lo, hi, divide=divide,
                                              unit_distance=4.0, round_ms=None)
                    best.append(1000 * (time.perf_counter() - t))
                times[name] = min(best)
            d = np.abs(pictures["today"] - pictures["compact"])
            row[f"frame_ms_divide_{divide}"] = times
            row[f"diff_divide_{divide}"] = {"same bits": bool(np.array_equal(pictures["today"], pictures["compact"])),
                                            "max": float(d.max()), "mean": float(d.mean())}
        mine = held(compact)
        row["held_GB"] = {"today renderer (beyond the octree)": total(held(today), exclude=set(base)) / GB,
                          "compact renderer (all of it, the field included)": total(mine) / GB,
                          "the octree itself": total(base) / GB}
        results[mode] = row
        print(mode, json.dumps(row, indent=1), flush=True)
        del today, compact, forest, corners
    with open(f"{S}/compact_render_{device}.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    {"check": check, "dwi": dwi}[what]()
