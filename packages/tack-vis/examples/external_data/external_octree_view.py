# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A Tack octree through a VTK pipeline as a ``vtkExternalDataObject`` (prototype).

    reader (Tack octree) -> limit depth (Tack) -> vtkPassThrough (VTK, C++)
        -> TackVolumeMapper (Tack, WebGPU window)
                         \\-> vtkExternalDataToDataObject -> vtkHyperTreeGrid (checks)

First the checks: the object's type through the C++ filter, its summary (what
ParaView's data information would read), a range, memory, the conversion; then the
window, the transfer functions over the summary's range, the camera on its bounds.

    python external_octree_view.py OCTREE.bp [--field tev] [--depth 2] [--check OUT]
"""

import argparse
import os
import sys
import time

from tack_external import (
    CELLS,
    TackOctreeExtractBox,
    TackOctreeLimitDepth,
    TackOctreeReader,
    octree_volume_mapper,
    summary_of,
)
from vtkmodules.vtkFiltersCore import vtkExternalDataToDataObject, vtkPassThrough

import tack

AMR = "/Volumes/T7/deepwaterimpact/tools/amr_volume"


def functions(lo, hi):
    from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
    from vtkmodules.vtkRenderingCore import vtkColorTransferFunction

    color, opacity = vtkColorTransferFunction(), vtkPiecewiseFunction()
    for x, c in ((0.0, (0.2, 0.0, 0.3)), (0.1, (0.8, 0.1, 0.1)), (0.4, (1.0, 0.6, 0.1)),
                 (1.0, (1.0, 1.0, 0.8))):
        color.AddRGBPoint(lo + x * (hi - lo), *c)
    for x, a in ((0.0, 0.0), (0.05, 0.05), (0.3, 0.4), (1.0, 0.9)):
        opacity.AddPoint(lo + x * (hi - lo), a)
    return color, opacity


def checks(reader, limit, passed, field):
    """What VTK sees of the octree, printed."""
    t = time.perf_counter()
    passed.Update()
    tack.sync()
    print(f"pipeline updated in {time.perf_counter() - t:.1f} s")
    for name, algorithm in (("reader", reader), ("limit depth", limit),
                            ("vtkPassThrough", passed)):
        data = algorithm.GetOutputDataObject(0)
        print(f"  {name:15s} {type(data).__name__:14s} C++ {data.GetClassName()}, "
              f"type id {data.GetDataObjectType()}, IsDataType('vtkTackOctree') "
              f"{data.IsDataType('vtkTackOctree')}, holds {data.dataset!r}"[:220])
    data = passed.GetOutputDataObject(0)
    print(f"  the same Tack dataset after the C++ filter: "
          f"{data.dataset is limit.GetOutputDataObject(0).dataset}")
    summary = summary_of(data)
    bounds = [0.0] * 6
    summary.GetBounds(bounds)
    print(f"  summary: kind {summary.GetKind()}, bounds {[f'{b:.3g}' for b in bounds]}, "
          f"cells {summary.GetNumberOfElements(CELLS):,}")
    for i in range(summary.GetNumberOfArrays()):
        print(f"    array {summary.GetArrayName(i)}: association "
              f"{summary.GetArrayAssociation(i)}, {summary.GetArrayNumberOfComponents(i)} "
              f"components, VTK type {summary.GetArrayDataType(i)}")
    value_range = [0.0, 0.0]
    ok = data.ComputeRange(field, CELLS, 0, value_range)
    print(f"  ComputeRange({field!r}): {ok}, {value_range}")
    print(f"  memory: {data.GetActualMemorySize() / 1024:.0f} MiB")
    return bounds, value_range


def convert_check(limit, bounds):
    """The conversion, through VTK's filter, of a box an eighth of the bounds a side
    at their centre (``TackOctreeExtractBox``, Tack)."""
    centre = [(bounds[2 * a] + bounds[2 * a + 1]) / 2 for a in range(3)]
    half = [(bounds[2 * a + 1] - bounds[2 * a]) / 16 for a in range(3)]
    box = TackOctreeExtractBox([c - h for c, h in zip(centre, half)],
                               [c + h for c, h in zip(centre, half)])
    box.SetInputConnection(limit.GetOutputPort())
    convert = vtkExternalDataToDataObject()
    convert.SetInputConnection(box.GetOutputPort())
    t = time.perf_counter()
    convert.Update()
    htg = convert.GetOutputDataObject(0)
    cd = htg.GetCellData()
    print(f"  converted (a box): {box.GetOutputDataObject(0).dataset.num_nodes:,} nodes -> "
          f"{htg.GetClassName()}, {htg.GetNumberOfCells():,} cells, {htg.GetMaxNumberOfTrees():,} "
          f"trees, arrays {[cd.GetArrayName(i) for i in range(cd.GetNumberOfArrays())]}, "
          f"{time.perf_counter() - t:.1f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("octree")
    parser.add_argument("--field", default="tev")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--size", default="1280x800")
    parser.add_argument("--check", default=None)
    args = parser.parse_args()
    tack.set_default_device(args.device)

    reader = TackOctreeReader(args.octree, fields=[args.field])
    limit = TackOctreeLimitDepth(depth=args.depth)
    limit.SetInputConnection(reader.GetOutputPort())
    passed = vtkPassThrough()
    passed.SetInputConnection(limit.GetOutputPort())
    bounds, (lo, hi) = checks(reader, limit, passed, args.field)
    convert_check(limit, bounds)

    sys.path.insert(0, AMR)
    import vtkmodules.vtkRenderingCore as rr
    import vtkmodules.vtkRenderingWebGPU  # noqa: F401  (the WebGPU window)
    from tack_view import BACKGROUND, grab, write_png
    from vtkmodules.vtkFiltersSources import vtkOutlineSource
    from vtkmodules.vtkRenderingCore import vtkVolume, vtkVolumeProperty

    mapper = octree_volume_mapper(args.field, AMR)
    mapper.SetInputConnection(passed.GetOutputPort())
    mapper.prepare()
    lo = max(lo, 0.04 * hi)          # the ambient values out of the opacity ramp
    color, opacity = functions(lo, hi)
    prop = vtkVolumeProperty()
    prop.SetColor(color)
    prop.SetScalarOpacity(opacity)
    prop.SetScalarOpacityUnitDistance(mapper.tack.cell)
    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)
    view = rr.vtkRenderer(background=BACKGROUND)
    box = vtkOutlineSource(bounds=bounds)       # the summary's bounds; held: ports own nothing
    outline_mapper = rr.vtkPolyDataMapper()
    outline_mapper.SetInputConnection(box.GetOutputPort())
    outline = rr.vtkActor(mapper=outline_mapper)
    outline.GetProperty().SetColor(0.9, 0.9, 0.9)
    view.AddActor(outline)
    view.AddVolume(volume)
    w, h = (int(v) for v in args.size.split("x"))
    window = rr.vtkRenderWindow(size=(w, h), off_screen_rendering=bool(args.check))
    window.SetWindowName("A Tack octree through a VTK pipeline (vtkExternalDataObject)")
    window.AddRenderer(view)
    camera = view.GetActiveCamera()
    camera.SetFocalPoint(0.0, 3.0e5, 0.0)
    camera.SetPosition(3.0e6, 1.4e6, 3.4e6)
    camera.SetViewUp(0, 1, 0)
    view.ResetCamera(*bounds)
    camera.Zoom(1.5)
    if args.check:
        os.makedirs(args.check, exist_ok=True)
        window.Render()
        window.Render()
        write_png(os.path.join(args.check, "external_octree.png"), grab(window))
        print(f"  a frame: {mapper.timings}")
        return
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

    interactor = rr.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())

    def key(caller, _):
        # Up and down change the Tack filter's depth: the pipeline re-executes, and
        # the mapper makes its renderer from the new octree.
        k = caller.GetKeySym()
        if k in ("Up", "Down"):
            limit.SetDepth(max(0, limit.depth + (1 if k == "Up" else -1)))
            t = time.perf_counter()
            window.Render()
            print(f"depth {limit.depth}: {time.perf_counter() - t:.1f} s")

    interactor.AddObserver("KeyPressEvent", key)
    print("drag rotates, scroll zooms, up/down the Tack filter's depth, q quits", flush=True)
    window.Render()
    interactor.Start()


if __name__ == "__main__":
    main()
