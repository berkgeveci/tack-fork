# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A direct march of the compact forest: no macrocells, no skipping structure. Each ray
goes leaf to leaf: the leaf at its point (a walk down from the root), to the face it
leaves by, and on. A hidden leaf, or one the table shows nothing of, is crossed in one
step. With leaf values a leaf is integrated exactly over its segment (no samples);
with corners (f32 or 16-bit codes) it is sampled within, steps of ``sample_distance``
of its side, one walk a leaf.

Usage: direct.py DEVICE"""

import os
import sys
import time

import numpy as np
from compact import CompactForest
from render_bench import table, view_of
from sampler import CompactRenderer, CompactSampler, _encode  # noqa: F401

import tack
from tack.rendering import OctreeRenderer
from tack.rendering._march import OPAQUE, _rays, _step_opacity, _transfer, ray_coefficients, transfer_table


@tack.kernel
def direct(sampler, starts, dirs, lengths, tf, lo, hi, unit, sample_distance, eps, out):
    for k in range(starts.shape[0]):
        p0 = starts[k]
        d = dirs[k]
        length = lengths[k]
        r = 0.0
        g = 0.0
        b = 0.0
        a = 0.0
        t = 0.0
        scale = 1.0 / (hi - lo)
        steps = 0
        while t < length and a < OPAQUE and steps < 1000000:
            steps += 1
            q = p0 + d * (t + eps)
            n, depth, fx, fy, fz = sampler.forest.locate(q)
            hx = sampler.forest.sx / tack.f32(1 << depth)
            hy = sampler.forest.sy / tack.f32(1 << depth)
            hz = sampler.forest.sz / tack.f32(1 << depth)
            # Where the ray leaves this leaf: the nearest face ahead along each axis.
            ex = 3.0e38
            ey = 3.0e38
            ez = 3.0e38
            if d[0] > 0.0:
                ex = (1.0 - fx) * hx / d[0]
            elif d[0] < 0.0:
                ex = fx * hx / (-d[0])
            if d[1] > 0.0:
                ey = (1.0 - fy) * hy / d[1]
            elif d[1] < 0.0:
                ey = fy * hy / (-d[1])
            if d[2] > 0.0:
                ez = (1.0 - fz) * hz / d[2]
            elif d[2] < 0.0:
                ez = fz * hz / (-d[2])
            leave = min(t + eps + min(ex, ey, ez), length)
            if leave <= t:
                leave = t + eps
            if n >= 0:
                if sampler.forest.is_hidden(n) == tack.u32(0):
                    if sampler.mode == 0:
                        c = _transfer(tf, (sampler.forest.values[n] - lo) * scale)
                        if c[3] > 0.0:
                            alpha = _step_opacity(c[3], (leave - t) / unit)
                            w = (1.0 - a) * alpha
                            r += w * c[0]
                            g += w * c[1]
                            b += w * c[2]
                            a += w
                    else:
                        # The leaf's lower corner, from the point and its place in it.
                        corner = q - tack.vec3(fx * hx, fy * hy, fz * hz)
                        side = min(hx, hy, hz)
                        count = max(int((leave - t) / (sample_distance * side)) + 1, 1)
                        stretch = (leave - t) / tack.f32(count)
                        for s in range(count):
                            if a < OPAQUE:
                                x = p0 + d * (t + (tack.f32(s) + 0.5) * stretch) - corner
                                ux = min(max(x[0] / hx, 0.0), 1.0)
                                uy = min(max(x[1] / hy, 0.0), 1.0)
                                uz = min(max(x[2] / hz, 0.0), 1.0)
                                e = n * 8
                                v00 = sampler.corner(e) * (1.0 - ux) + sampler.corner(e + 1) * ux
                                v10 = sampler.corner(e + 2) * (1.0 - ux) + sampler.corner(e + 3) * ux
                                v01 = sampler.corner(e + 4) * (1.0 - ux) + sampler.corner(e + 5) * ux
                                v11 = sampler.corner(e + 6) * (1.0 - ux) + sampler.corner(e + 7) * ux
                                v = (v00 * (1.0 - uy) + v10 * uy) * (1.0 - uz) + (v01 * (1.0 - uy) + v11 * uy) * uz
                                c = _transfer(tf, (v - lo) * scale)
                                if c[3] > 0.0:
                                    alpha = _step_opacity(c[3], stretch / unit)
                                    w = (1.0 - a) * alpha
                                    r += w * c[0]
                                    g += w * c[1]
                                    b += w * c[2]
                                    a += w
            t = leave
        out[k] = tack.vec4(r, g, b, a)


def render_direct(renderer, view, size, tf_table, lo, hi, unit_distance=1.0, sample_distance=0.5):
    """``renderer``'s (a CompactRenderer's) sampler marched directly."""
    w, h = (int(v) for v in size)
    count = w * h
    coefficients, relative = ray_coefficients(view, renderer.extent, renderer.sample_origin,
                                              renderer.extent)
    with renderer.device:
        starts = tack.empty((count,), tack.vec3(tack.f32))
        dirs = tack.empty((count,), tack.vec3(tack.f32))
        lengths = tack.empty((count,), tack.f32)
        _rays(tack.array(coefficients), tack.empty((1,), tack.f32), 0, w, h, *relative, 0,
              starts, dirs, lengths)
        out = tack.empty((count,), tack.vec4(tack.f32))
        tf = tack.array(transfer_table(tf_table), tack.vec4())
        cell = renderer.cell
        direct(renderer.sampler, starts, dirs, lengths, tf, float(lo), float(hi),
               float(unit_distance * cell), float(sample_distance), float(1e-3 * cell), out)
        return out.numpy().reshape(h, w, 4)


def main():
    import json

    import tack.dataset as td

    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    S = os.environ.get("OCTREE_BENCH", os.path.expanduser("~/octree-bench"))
    o = np.load(f"{S}/o15159.npz")
    roots = td.rectilinear_grid(o["ax"], o["ay"], o["az"], dtype=tack.f32)
    octree = td.OctreeDataSet(roots, o["tree"], o["level"].astype(np.int64), o["key"],
                              fields={"tev": o["tev"]}, _ordered=True)
    del o
    forest = CompactForest(octree, "tev")
    size = (1920, 1080)
    results = {}
    for mode in ("leaf", "corners", "coded"):
        today = OctreeRenderer(octree, "tev", "corners" if mode == "coded" else mode)
        corners = None
        if mode != "leaf":
            c = today.sampler.corners.numpy().reshape(-1, 8)[forest.order]
            corners = tack.array(np.ascontiguousarray(c).reshape(-1), tack.f32)
            del c
        compact = CompactRenderer(forest, mode, corners, value_range=today.range)
        del corners
        view = view_of(today.bounds, size)
        lo, hi = today.range
        row = {}
        pics = {}
        for name, run in (("today", lambda: today.render(view, size, table(), lo, hi, unit_distance=4.0,
                                                         round_ms=None)),
                          ("compact sampled", lambda: compact.render(view, size, table(), lo, hi,
                                                                     unit_distance=4.0, round_ms=None)),
                          ("compact direct", lambda: render_direct(compact, view, size, table(), lo, hi,
                                                                   unit_distance=4.0))):
            run()
            best = []
            for _ in range(3):
                t = time.perf_counter()
                pics[name] = run()
                best.append(1000 * (time.perf_counter() - t))
            row[name + " ms"] = min(best)
        for name in ("compact sampled", "compact direct"):
            dd = np.abs(pics[name] - pics["today"])
            row[name + " vs today"] = {"max": float(dd.max()), "mean": float(dd.mean()),
                                       "alpha mean": float(pics[name][..., 3].mean())}
        row["today alpha mean"] = float(pics["today"][..., 3].mean())
        results[mode] = row
        print(mode, json.dumps(row, indent=1), flush=True)
        np.save(f"{S}/direct_{mode}_{sys.argv[1]}.npy", pics["compact direct"])
        np.save(f"{S}/today_{mode}_{sys.argv[1]}.npy", pics["today"])
        del today, compact
    with open(f"{S}/direct_{sys.argv[1]}.json", "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
