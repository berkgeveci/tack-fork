"""One filter on one kind of dataset (``uniform``, ``curvilinear``, ``unstructured``),
in one process on the CPU, measured as the AMR audit measures: the peak it allocates
(Tack's count), what it leaves allocated, what it leaves cached on the dataset, its
output's own memory, its time. ``python audit.py KIND FILTER`` prints one JSON line;
``TRACE=1`` adds the peak by allocation site."""
import gc, json, os, sys, time
import numpy as np
import tack
import tack.dataset as td
sys.path.insert(0, os.path.dirname(__file__))
from held import held

kind, name = sys.argv[1], sys.argv[2]
f32 = np.float32


def from_vtk(path, scalar, vector):
    from tack.interop.vtk import vtk_to_dataset
    from vtkmodules.vtkIOXML import vtkXMLStructuredGridReader, vtkXMLUnstructuredGridReader

    reader = vtkXMLStructuredGridReader if path.endswith(".vts") else vtkXMLUnstructuredGridReader
    data = vtk_to_dataset(reader(file_name=path)(), dtype=tack.f32)
    parts = [data.fields[c].values.numpy().reshape(-1) for c in vector]
    data.fields["velocity"] = td.Field(td.H1(data), tack.array(np.stack(parts, 1).astype(f32),
                                                               tack.vec3(tack.f32)))
    return data, scalar


def uniform():
    n = 320
    data = td.uniform_grid((n, n, n), spacing=(1.0 / (n - 1),) * 3, dtype=tack.f32)
    x = np.linspace(0, 1, n, dtype=f32)
    z, y, xx = np.meshgrid(x, x, x, indexing="ij")
    w = (np.sin(9 * xx) * np.cos(7 * y) + np.sin(5 * z) * np.cos(11 * xx * y)).astype(f32)
    data.fields["wavelet"] = td.Field(td.H1(data), tack.array(w.reshape(-1)))
    cx, cy = xx - 0.5, y - 0.5
    v = np.stack([-cy, cx, 0.2 * np.ones_like(cx)], -1).astype(f32).reshape(-1, 3)
    data.fields["velocity"] = td.Field(td.H1(data), tack.array(v, tack.vec3(tack.f32)))
    data.fields["temperature"] = td.Field(td.H1(data), tack.array((300 + 10 * w * z).reshape(-1)))
    del x, z, y, xx, w, v, cx, cy
    return data, "wavelet"


if kind == "uniform":
    data, S = uniform()
elif kind == "curvilinear":
    data, S = from_vtk("/Volumes/T7/data/LANL-Fire-Jeremy-Sauer/comp.out.25500_part.vts", "Th",
                       ("u", "v", "w"))
else:
    data, S = from_vtk("/Volumes/T7/data/processed/DLR/m6.vtu", "pressure",
                       ("x_velocity", "y_velocity", "z_velocity"))
gc.collect()
xyz = np.asarray(data.world_positions(), np.float64).reshape(-1, 3)
lo, hi = xyz.min(0), xyz.max(0)
del xyz
c = tuple((lo + hi) / 2)
diag = float(np.linalg.norm(hi - lo))
st = td.statistics(data, S)
sd = float(np.sqrt(st.population_variance))
value = float(st.mean + sd)
rng = np.random.default_rng(0)
seeds = (np.asarray(c) + (rng.random((1000, 3)) - 0.5) * (hi - lo) * 0.5).astype(f32)
points = (lo + rng.random((100_000, 3)) * (hi - lo)).astype(f32)
grid = td.uniform_grid((128, 128, 128), origin=tuple(lo),
                       spacing=tuple(float(v) for v in (hi - lo) / 127), dtype=tack.f32)
sphere = td.Sphere(c, 0.15 * diag)
plane = td.Plane(c, (0, 0, 1))
structured = kind != "unstructured"
setup = {}
if name == "flow_quantities":
    data.fields["g"] = td.gradients(data, "velocity", at="points")
if name in ("ghost_cells",):
    setup["pieces"] = td.split(data, 8) if structured else None
angle = 0.3
rot = np.array([[np.cos(angle), -np.sin(angle), 0, 0], [np.sin(angle), np.cos(angle), 0, 0],
                [0, 0, 1, 0], [0, 0, 0, 1]])
FILTERS = {
    "advect": lambda: td.advect(data, "velocity", seeds, 0.002 * diag, 200, step_unit="length"),
    "streamlines": lambda: td.streamlines(data, "velocity", seeds, 0.002 * diag, 200,
                                          step_unit="length"),
    "as_polyhedra": lambda: td.as_polyhedra(data),
    "boundary_faces": lambda: td.boundary_faces(data),
    "cell_centers": lambda: td.cell_centers(data),
    "cell_geometry": lambda: td.cell_geometry(data),
    "cell_ids": lambda: td.cell_ids(data),
    "cell_quality": lambda: td.cell_quality(data),
    "clip": lambda: td.clip(data, plane),
    "connected_components": lambda: td.connected_components(data),
    "contour": lambda: td.contour(data, S, value),
    "cross": lambda: td.cross(data, "velocity", "velocity"),
    "cylindrical": lambda: td.cylindrical(data),
    "dot": lambda: td.dot(data, "velocity", "velocity"),
    "edge_lengths": lambda: td.edge_lengths(data),
    "entropy": lambda: td.entropy(data, S),
    "extract_cells": lambda: td.extract_cells(data, np.arange(1000)),
    "extract_extent": lambda: td.extract_extent(data, tuple(
        v for d in data.topology.point_dims for v in (d // 4, 3 * d // 4))),
    "extract_geometry": lambda: td.extract_geometry(data, sphere),
    "extract_points": lambda: td.extract_points(data, sphere),
    "extract_surface": lambda: td.extract_surface(data),
    "face_centers": lambda: td.face_centers(data),
    "face_geometry": lambda: td.face_geometry(data),
    "finite_differences": lambda: td.finite_differences(data, S),
    "flow_quantities": lambda: td.flow_quantities(data, "g"),
    "ghost_cells": lambda: td.ghost_cells(setup["pieces"]),
    "gradients": lambda: td.gradients(data, S),
    "gradients_points": lambda: td.gradients(data, "velocity", at="points"),
    "implicit_values": lambda: td.implicit_values(data, sphere),
    "integrate": lambda: td.integrate(data),
    "isovolume": lambda: td.isovolume(data, S, value, float(st.max)),
    "log_values": lambda: td.log_values(data, "velocity" if False else S, min_value=1e-6),
    "magnitude": lambda: td.magnitude(data, "velocity"),
    "mask": lambda: td.mask(data, 10),
    "mask_points": lambda: td.mask_points(data, 10),
    "merge_points": lambda: td.merge_points(data),
    "point_elevation": lambda: td.point_elevation(data),
    "point_ids": lambda: td.point_ids(data),
    "probe": lambda: td.probe(data, points),
    "project": lambda: td.project(data, S, td.Constant(data)),
    "shrink": lambda: td.shrink(data),
    "slice": lambda: td.slice(data, plane),
    "slice_plane": lambda: td.slice_plane(data, c, (0, 0, 1)),
    "spherical": lambda: td.spherical(data),
    "split": lambda: td.split(data, 8),
    "statistics": lambda: td.statistics(data, S),
    "subdivide": lambda: td.subdivide(data),
    "tetrahedralize": lambda: td.tetrahedralize(data),
    "threshold": lambda: td.threshold(data, S, value, float(st.max)),
    "threshold_points": lambda: td.threshold_points(data, S, value, float(st.max)),
    "transform": lambda: td.transform(data, rot),
    "values_at_centers": lambda: td.values_at_centers(data, S),
    "voxelize": lambda: td.voxelize(data, grid),
    "warp": lambda: td.warp(data, "velocity", 0.01),
}
if name == "list":
    print(" ".join(FILTERS))
    raise SystemExit


def total(parts):
    return sum(parts.values())


gc.collect()
before = held(data)
live0 = tack.memory_info().live
tack.reset_peak_memory()
tracing = bool(os.environ.get("TRACE"))
if tracing:
    import trace as tracer
    tracer.start()
t = time.perf_counter()
error = None
try:
    out = FILTERS[name]()
except Exception as e:                                  # reported, not raised
    out, error = None, f"{type(e).__name__}: {str(e)[:200]}"
ms = 1000 * (time.perf_counter() - t)
peak = tack.memory_info().peak - live0
composition = tracer.stop() if tracing else None
out_bytes = (total(held((data, out), root="both")) - total(held(data))
             if out is not None and not isinstance(out, (float, int)) else 0)
del out
gc.collect()
left = tack.memory_info().live - live0
after = held(data)
grew = {f"{k[0]} ({k[1]})": b - before.get(k, 0) for k, b in after.items() if b > before.get(k, 0)}
print(json.dumps({"kind": kind, "filter": name, "peak": peak, "left": left,
                  "cached": total(after) - total(before),
                  "top": sorted(grew.items(), key=lambda kv: -kv[1])[:6], "out": out_bytes,
                  "ms": ms, "error": error, "data": total(before),
                  "cells": data.num_cells, "points": data.num_points,
                  "composition": composition}), flush=True)
