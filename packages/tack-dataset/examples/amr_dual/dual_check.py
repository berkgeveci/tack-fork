# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Crack-free contours of AMR by the dual mesh (study): watertightness and area."""
import sys

import numpy as np

import tack
import tack.dataset as td

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "tests"))
from test_amr import amr_of, image

from tack.dataset.algorithms._amr_dual import dual_grid
from tack.dataset.ghosts import Ghosts


def triangles(surface):
    t = surface.topology
    conn = np.asarray(t.connectivity.numpy() if hasattr(t.connectivity, "numpy") else t.connectivity).astype(np.int64)
    off = np.asarray(t.offsets.numpy() if hasattr(t.offsets, "numpy") else t.offsets).astype(np.int64)
    sizes = np.diff(off)
    assert (sizes == 3).all(), set(sizes.tolist())
    return conn.reshape(-1, 3), surface.positions().astype(np.float64)

def report(label, tri, pos):
    degenerate = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
    good = tri[~degenerate]
    edges = np.sort(np.concatenate([good[:, [0, 1]], good[:, [1, 2]], good[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    a, b, c = pos[good[:, 0]], pos[good[:, 1]], pos[good[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = areas.sum()
    # Duplicates (the same three points, any order), zero-area triangles of distinct
    # points, and orientation: an edge two triangles share is walked once each way.
    duplicates = len(good) - len(np.unique(np.sort(good, axis=1), axis=0))
    flat = int((areas <= 1e-12 * max(area, 1e-300)).sum())
    directed = np.concatenate([good[:, [0, 1]], good[:, [1, 2]], good[:, [2, 0]]])
    _, once = np.unique(directed, axis=0, return_counts=True)
    same_way = int((once > 1).sum())
    print(f"  {label}: {len(good)} triangles ({int(degenerate.sum())} degenerate dropped), "
          f"open edges {int((counts == 1).sum())}, non-manifold {int((counts > 2).sum())}, "
          f"duplicates {duplicates}, zero-area {flat}, edges walked the same way twice "
          f"{same_way}, area {area:.6g}")

def merged(tri, pos):
    """Points merged by position (rounded), as VTK's clean would."""
    keys = np.round(pos, 9)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1)[tri], pos

def naive(amr, name, value):
    tris, poss, base = [], [], 0
    for _, box in amr:
        s = td.contour(box, td.project(box, name, td.H1(box)), value)
        if s.num_cells:
            t, p = triangles(s)
            tris.append(t + base); poss.append(p); base += len(p)
    t, p = np.concatenate(tris), np.concatenate(poss)
    report("box by box, points merged", *merged(t, p))

def check(label, amr, name, value):
    print(label, amr)
    dual = dual_grid(amr, [name])
    print(f"  dual mesh: {dual.num_cells} hexahedra over {dual.num_points} cell centres")
    s = td.contour(dual, name, value)
    report("dual mesh", *triangles(s))
    crossed = dual_grid(amr, [name], crossing=(name, value))
    s2 = td.contour(crossed, name, value)
    print(f"  crossed dual cells only: {crossed.num_cells} hexahedra")
    report("dual mesh, crossed cells", *triangles(s2))
    naive(amr, name, value)

def radial(amr, centre, name="r"):
    for _, box in amr:
        c = td.cell_centers(box).values.numpy().reshape(-1, 3)
        box.fields[name] = td.Field(td.Constant(box), tack.array(np.linalg.norm(c - centre, axis=1)))
    return amr

def levels3(ratio=2, hide=0.0, rng=None):
    if ratio == 2:
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                [((6, 6, 6), (4, 2, 2))]]
        h = [1.0, 0.5, 0.25]
        ratios = [2, 2]
    else:
        spec = [[((0, 0, 0), (6, 6, 6))], [((4, 4, 4), (12, 8, 8))]]
        h = [1.0, 0.25]
        ratios = [4]
    boxes = [[image(lo, cells, hh) for lo, cells in lv] for lv, hh in zip(spec, h)]
    if hide:
        for lv in boxes:
            for b in lv:
                m = np.where(rng.random(b.num_cells) < hide, Ghosts.HIDDENCELL, 0).astype(np.uint8)
                b.ghosts = Ghosts(cells=tack.array(m))
    return amr_of(boxes, ratios=ratios)

tack.set_default_device("cpu")
check("Tack's 3-level test hierarchy, a sphere of radius 1.4", radial(levels3(), (3.2, 2.0, 1.9)), "r", 1.4)
check("ratio 4, a sphere of radius 1.6", radial(levels3(4), (2.6, 2.4, 2.3)), "r", 1.6)
check("hidden cells (5%), the sphere of radius 1.4", radial(levels3(hide=0.05, rng=np.random.default_rng(1)), (3.2, 2.0, 1.9)), "r", 1.4)

try:
    import vtkmodules.vtkCommonDataModel  # noqa
    from vtkmodules.vtkFiltersAMR import vtkAMRGaussianPulseSource, vtkAMRContourFilter
    from vtkmodules.vtkFiltersCore import vtkCellDataToPointData, vtkCleanPolyData, vtkAppendPolyData, vtkTriangleFilter
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from tack.interop.vtk import vtk_to_dataset
    src = vtkAMRGaussianPulseSource(dimension=3); src.SetPulseOrigin(-0.5, -0.75, 1.25); src.Update()
    amr = vtk_to_dataset(src.GetOutput(), dtype=tack.f64)
    vals = np.concatenate([b.fields["Gaussian-Pulse"].values.numpy() for _, b in amr])
    value = 0.25 * float(vals.max())
    check(f"VTK's Gaussian pulse, value {value:.4g}", amr, "Gaussian-Pulse", value)
    c2p = vtkCellDataToPointData(); c2p.SetInputConnection(src.GetOutputPort())
    con = vtkAMRContourFilter(); con.SetInputConnection(c2p.GetOutputPort())
    con.SetInputArrayToProcess(0, 0, 0, 0, "Gaussian-Pulse"); con.SetContourValues([value]); con.Update()
    out = con.GetOutput()
    app = vtkAppendPolyData()
    for i in range(out.GetNumberOfPartitions()):
        p = out.GetPartition(i)
        if p is None or p.GetNumberOfCells() == 0: continue
        surf = vtkDataSetSurfaceFilter(); surf.SetInputData(p); surf.Update(); app.AddInputData(surf.GetOutput())
    app.Update()
    clean = vtkCleanPolyData(); clean.SetInputConnection(app.GetOutputPort())
    tri = vtkTriangleFilter(); tri.SetInputConnection(clean.GetOutputPort()); tri.Update()
    poly = tri.GetOutput()
    from vtkmodules.util.numpy_support import vtk_to_numpy
    pos = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    t = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    report("vtkAMRContourFilter (cell data to points per box), cleaned", t, pos)
except ImportError as e:
    print("no VTK", e)
