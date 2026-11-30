# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Frames of a video of flow past a finite cylinder in 3D: the scene of
``sphere_view.py --body cylinder`` rendered offscreen, a frame every ``--steps``
level-0 steps, so that the shedding plays at a human pace (``--steps 8`` at 24
frames a second: a shedding period, about 400 steps at Re 200, in about two
seconds). Two views with one camera:

- above, the wake: a surface of constant vorticity magnitude, contoured on the
  solver's own octree by the study's octree contour;
- below, the same view with the surface translucent and the octree's cells on
  the mid-plane drawn in place, coloured by vorticity magnitude, their edges
  showing the levels as they follow the shed vortices.

D3Q27 lattice Boltzmann on an adaptive octree of three levels, remeshed every
``--every`` steps (``tack.dataset.octree_lbm``, ``octree_lbm_adapt``).

    cylinder_video.py --out DIR [--re 200] [--length 2] [--diameter 8]
                      [--start 1600] [--frames 960] [--steps 8] [--every 16]
                      [--size 1920x1080] [--level 1.5] [--device metal]

Writes ``DIR/frame_00000.png`` and on; encode them with ffmpeg at 24 fps. Run it
on VTK's WebGPU build (``cylinder_video.sh``)."""

import argparse
import os
import time

import numpy as np
import vtkmodules.vtkCommonDataModel  # pythonic constructors
import vtkmodules.vtkRenderingCore as rr
import vtkmodules.vtkRenderingWebGPU  # noqa: F401  (the WebGPU window)
from sphere_view import U, _near_cylinder, polydata, text
from vortex_view import SEQUENTIAL
from vtkmodules.vtkCommonCore import vtkFloatArray
from vtkmodules.vtkFiltersSources import vtkCylinderSource, vtkOutlineSource
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

import tack
from tack.algorithms import gather
from tack.dataset import octree_contour
from tack.dataset import octree_lbm as lb
from tack.dataset.octree_lbm_adapt import adapt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--re", type=float, default=200.0)
    parser.add_argument("--length", type=float, default=2.0, help="in diameters")
    parser.add_argument("--diameter", type=float, default=8.0, help="in root cells")
    parser.add_argument("--start", type=int, default=1600, help="steps before the first frame")
    parser.add_argument("--frames", type=int, default=960)
    parser.add_argument("--steps", type=int, default=8, help="level-0 steps a frame")
    parser.add_argument("--every", type=int, default=16, help="level-0 steps between remeshes")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--level", type=float, default=1.5,
                        help="the surface's vorticity, in free-stream speed / diameter")
    parser.add_argument("--device", default="metal")
    parser.add_argument("--distance", type=float, default=0.95,
                        help="the camera's distance from the domain's middle, in domain lengths")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.split("x"))
    os.makedirs(args.out, exist_ok=True)

    tack.set_default_device(args.device)
    dtype = tack.f64 if args.device == "cpu" else tack.f32
    d = args.diameter
    half = 0.5 * args.length * d
    nx, ny, nz = int(10 * d), int(5 * d), round(2 * half + 4 * d)
    xc, yc, zc = 2.5 * d, ny / 2, nz / 2
    tau = 3 * U * d / args.re + 0.5
    region = (xc - 1.5 * d, nx - 14)

    def pinned_on_device(x, y, z, out):
        _near_cylinder(x, y, z, xc, yc, zc, 0.5 * d, half, 0.35 * d, out)

    def solid(x, y, z):
        return (np.hypot(x - xc, y - yc) < 0.5 * d) & (np.abs(z - zc) < half)

    def remesh(s, **extra):
        return adapt(s, 0.01, 0.005, finest=2, pinned_on_device=pinned_on_device, region=region,
                     **extra)

    begin = time.perf_counter()
    s = lb.LBM(lb.uniform_mesh((nx, ny, nz), periodic=(False, True, True)), tau, inflow=U,
               regularized=True, sponge=(nx - 12, 0.1), dtype=dtype)
    for _ in range(2):
        s, _ = remesh(s)
    s, _ = remesh(s, solid=solid)
    c, _ = s.centres()
    fluid = s.role != lb.SOLID
    kick = 0.1 * U * np.exp(-((c[:, 0] - xc - d) ** 2 + (c[:, 1] - yc - 2) ** 2 +
                              (c[:, 2] - zc) ** 2) / d ** 2)
    s.initialize(1.0, np.where(fluid, U, 0.0), np.where(fluid, kick, 0.0), 0.0)
    print(f"{int(s.computational().sum())} cells to start, Re {args.re:g}, tau {tau:.4f}; "
          f"Tack on {tack.device(args.device)} in {s.dtype} "
          f"({time.perf_counter() - begin:.1f} s)", flush=True)

    # -- the scene -------------------------------------------------------------------------
    window = rr.vtkRenderWindow(size=(width, height), off_screen_rendering=True)
    above = rr.vtkRenderer(background=(1, 1, 1))
    above.SetViewport(0, 0.5, 1, 1)
    below = rr.vtkRenderer(background=(1, 1, 1))
    below.SetViewport(0, 0, 1, 0.5)
    # Down the cylinder's axis (z), tilted to show its ends: the wake runs left to
    # right and the mid-plane faces the camera.
    camera = above.GetActiveCamera()
    view = np.array([-0.42, 0.5, 1.0])
    view /= np.linalg.norm(view)
    focal = np.array([0.53 * nx, yc, zc])
    camera.SetFocalPoint(*focal)
    camera.SetPosition(*(focal + args.distance * nx * view))
    camera.SetViewUp(0, 1, 0)
    camera.SetViewAngle(30)
    below.SetActiveCamera(camera)                  # one camera: the two views match

    surface_mappers = []
    for renderer, opacity in ((above, 1.0), (below, 0.3)):
        mapper = rr.vtkPolyDataMapper()
        actor = rr.vtkActor(mapper=mapper)
        actor.GetProperty().SetColor(0.35, 0.6, 0.85)
        actor.GetProperty().SetSpecular(0.3)
        actor.GetProperty().SetOpacity(opacity)
        renderer.AddActor(actor)
        surface_mappers.append(mapper)
        shape = vtkCylinderSource(radius=d / 2, height=2 * half, resolution=64)
        shape_mapper = rr.vtkPolyDataMapper()
        shape_mapper.SetInputConnection(shape.GetOutputPort())
        body = rr.vtkActor(mapper=shape_mapper)
        body.GetProperty().SetColor(0.45, 0.45, 0.48)
        body.RotateX(90)                            # VTK's cylinder is along y: turned to z
        body.SetPosition(xc, yc, zc)
        renderer.AddActor(body)
        box = vtkOutlineSource(bounds=(0, nx, 0, ny, 0, nz))
        box_mapper = rr.vtkPolyDataMapper()
        box_mapper.SetInputConnection(box.GetOutputPort())
        outline = rr.vtkActor(mapper=box_mapper)
        outline.GetProperty().SetColor(0.3, 0.3, 0.3)
        renderer.AddActor(outline)

    slice_mapper = rr.vtkPolyDataMapper()
    slice_mapper.SetScalarModeToUseCellData()
    slice_mapper.SetLookupTable(SEQUENTIAL)
    slice_mapper.SetScalarRange(0, 3)
    below.AddActor(rr.vtkActor(mapper=slice_mapper))
    edges_mapper = rr.vtkPolyDataMapper()
    edges_mapper.ScalarVisibilityOff()
    edges = rr.vtkActor(mapper=edges_mapper)
    edges.GetProperty().SetRepresentationToWireframe()
    edges.GetProperty().SetColor(0.15, 0.15, 0.15)
    edges.GetProperty().SetOpacity(0.45)
    below.AddActor(edges)

    text(above, 0.012, 0.9, 22).SetInput(
        f"Flow past a finite cylinder, Re {args.re:g}: a surface of constant vorticity")
    text(below, 0.012, 0.9, 22).SetInput(
        "The same, with the adaptive octree's cells on the mid-plane, coloured by vorticity")
    status = text(below, 0.012, 0.03, 18)
    credit = text(above, 0.012, 0.03, 18)
    device = {"metal": "Metal", "cpu": "the CPU", "cuda": "CUDA", "hip": "HIP"}.get(
        tack.device(args.device).type, args.device)
    credit.SetInput(f"D3Q27 lattice Boltzmann on an adaptive octree of three levels, "
                    f"Tack on {device}")
    window.AddRenderer(above)
    window.AddRenderer(below)

    state = {}

    def attach(s):
        """Show solver ``s``: its mid-plane's cells; its solids hidden for the contour."""
        c, side = s.centres()
        cut = np.flatnonzero((np.isin(s.role, (lb.REAL, lb.INTERFACE, lb.SOLID))) &
                             (np.abs(c[:, 2] - zc) < side / 2 + 1e-9))
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.5
        xy = (c[cut, None, :2] + side[cut, None, None] * corners[None]).reshape(-1, 2)
        points = np.column_stack([xy, np.full(len(xy), zc)])
        plane = polydata(points, np.arange(4 * len(cut)), 4)
        values = vtkFloatArray(np.zeros(len(cut), np.float32))
        values.SetName("vorticity")
        plane.cell_data.AddArray(values)
        plane.cell_data.SetActiveScalars("vorticity")
        slice_mapper.SetInputData(plane)
        edges_mapper.SetInputData(plane)
        marks = s.octree.marks.numpy().copy()
        marks[s.role == lb.SOLID] |= 32                # HIDDENCELL: no surface around solids
        with s.octree.device:
            s.octree.marks = tack.array(marks, tack.u8)
            cut_d = tack.array(cut.astype(np.int64))
        state.update(solver=s, plane=plane, values=values, cut=cut_d,
                     solid=s.role[cut] == lb.SOLID, cells=int(s.computational().sum()))

    def show():
        s = state["solver"]
        s.fill_ghosts()
        with s.octree.device:
            w = s.vorticity()
            s.octree.fields["w"] = w
            values = gather(w, state["cut"]).numpy() * d / U
        values[state["solid"]] = 0.0
        np.asarray(state["values"])[:] = values.astype(np.float32)
        state["values"].Modified()
        state["plane"].Modified()
        wake = octree_contour.contour(s.octree, "w", args.level * U / d)
        points = np.asarray(wake.positions(), np.float64).reshape(-1, 3)
        surface = polydata(points, wake.topology.connectivity.numpy(), 3)
        for mapper in surface_mappers:
            mapper.SetInputData(surface)
        status.SetInput(f"step {s.steps}   {state['cells']:,} cells   "
                        f"t = {s.steps * U / d:.0f} D/U")

    def advance(steps):
        s = state["solver"]
        for _ in range(steps // args.steps):
            s.step(args.steps)
            if s.steps % args.every < args.steps:
                s, _ = remesh(s)
                attach(s)

    attach(s)
    if args.start:
        t = time.perf_counter()
        while state["solver"].steps < args.start:
            advance(min(256, args.start - state["solver"].steps))
        print(f"{args.start} steps first: {time.perf_counter() - t:.0f} s", flush=True)

    grab = vtkWindowToImageFilter(input=window, read_front_buffer=False)
    writer = vtkPNGWriter()
    writer.SetInputConnection(grab.GetOutputPort())
    t = time.perf_counter()
    for frame in range(args.frames):
        if frame:
            advance(args.steps)
        show()
        window.Render()
        grab.Modified()
        writer.SetFileName(os.path.join(args.out, f"frame_{frame:05d}.png"))
        writer.Write()
        if frame % 24 == 0:
            done = frame + 1
            print(f"frame {done}/{args.frames}, step {state['solver'].steps}, "
                  f"{state['cells']:,} cells, {(time.perf_counter() - t) / done:.2f} s a frame",
                  flush=True)


if __name__ == "__main__":
    main()
