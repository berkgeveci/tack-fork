# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What Tack's volume mappers share (study, ``demo/trame-amr``): a
``vtkPythonWebGPUVolumeMapper`` (VTK's WebGPU renderer) whose picture a Tack renderer
marches from the mapper's input, a ``vtkTackDataSet``, through the volume property's
transfer functions. ``octree_data.octree_volume_mapper`` and
``amr_data.amr_volume_mapper`` subclass ``volume_mapper_class()``, saying what input
they take (``data_type``), the fields it holds (``fields_of``) and how to make the
renderer (``make_renderer``). The renderer is the AMR volume work's: it has
``bounds``, ``table(color, opacity, lo, hi, size)``, ``render(camera, size, table, lo,
hi, depth, unit_distance=, aspect=, ...)`` and ``timings``.

The volume property's opacity unit distance is counted in the volume's finest cells
(VTK's default, 1, is one). While the camera moves (the window's desired update rate
at least 1) the picture is half the size, with longer steps.

``progressive`` (off by default) draws a still frame a part a render: each render
marches bands of rows (``1 / bands`` of the picture each) until ``part_ms`` have
passed, and shows the rows done and the last moving picture, scaled up, for the
rest, and sets ``pending`` while rows are left. An application renders again while
``pending`` (on a later turn of its event loop, so that a press can come first: the
next render is then a moving one, which gives the still frame up). A finished still
frame is kept: drawn again for the same view, data and functions, it costs no march.
With an ``interactive_renderer``, a still frame starts from it at full size, shown at
once, and the bands replace it. ``yield_when`` (None by default), if set, is called
between bands: when it says true the render ends there, as if its time were up (an
application rendering on a thread of its own gives way to what waits for it).

``background_stills`` (off by default) marches a progressive still frame in one render
on a thread of its own instead of in bands, for renderers whose every render costs
much whatever its size (a mesh's march, rounds of searches): the stand-in shows
meanwhile, ``waiting`` says the thread runs (nothing new to draw yet, so an application
need not render), and a moving frame or another view stops it within a round (the
renderer's ``render`` takes ``stop``, with ``still_options`` bounding its rounds:
``round_ms``). The thread gets the camera as a fixed matrix and copies of the depth
and tables: it calls nothing of VTK's.

``interactive_renderer`` (None by default), if set, draws the moving pictures instead:
a cheaper stand-in (a mesh's field resampled on an image, say), its opacity scaled
so that a unit distance means the same length in both.

The renderer a mapper makes of its input (``make_renderer``: a dataset's acceleration
structures, seconds for a large octree) is the mapper's: it lives as long as the mapper
draws that data. ``prepare(data, name, second)`` makes one on another thread (an
application's pipeline, as it hands the data over) and returns it, and the mapper that
will draw the data takes it with ``adopt`` rather than stopping its frames to make it.
Nothing is kept with the data object: a renderer kept there (shared by the data's
copies) lived as long as any copy, after the representation that wanted it was gone.

``second_array`` (a field name, or None) adds a second field to the same march,
classified by ``second_functions`` (a ``vtkColorTransferFunction`` and a
``vtkPiecewiseFunction``), where the subclass's renderer takes one (``takes_second``).
"""

import threading
import time
from functools import cache

import numpy as np

__all__ = ["volume_mapper_class"]


@cache
def volume_mapper_class():
    """The base class (made on first use: it needs VTK's WebGPU Python volume mapper)."""
    from vtkmodules.util.vtkWebGPUVolumeMapper import VTKPythonWebGPUVolumeMapperBase
    from vtkmodules.vtkCommonCore import vtkFloatArray

    class TackVolumeMapperBase(VTKPythonWebGPUVolumeMapperBase):
        #: The input's data object type (a ``vtkTackDataSet``).
        data_type = None
        #: Whether ``make_renderer`` takes a second field.
        takes_second = True
        #: Whether a renderer made by another mapper (``prepare``) can be handed to
        #: this one (``adopt``, see the module): not where ``make_renderer`` also sets
        #: the mapper up (the mesh volume's stand-in).
        keeps_renderers = True

        def __init__(self):
            VTKPythonWebGPUVolumeMapperBase.__init__(self)
            #: Still frames in bands of rows (see the module).
            self.progressive = False
            self.bands = 32
            self.part_ms = 80.0
            #: Called between bands: true ends the render there (see the module).
            self.yield_when = None
            #: Whether a progressive still frame has rows left.
            self.pending = False
            self._still = None                 # (key, picture bottom row first, rows done)
            self.tack = None
            self._made = None
            self._table = (None, None, None, None)
            self._image = None
            self._image_size = None
            self.sample_distance = 0.5
            #: Still frames' rays start a random part of a step in, times this (0:
            #: none): noise in place of the bands steps make on curved shells.
            self.still_jitter = 0.0
            self.interactive_sample_distance = 1.0
            self.interactive_steps = 400
            self.interactive_scale = 0.5
            self.table_size = 256
            #: Draws the moving pictures where set (see the module).
            self.interactive_renderer = None
            #: Still frames marched on a thread (see the module), and the renderer's
            #: options for them.
            self.background_stills = False
            self.still_options = {}
            self._worker = None                 # (thread, key, result holder)
            self._cancel = threading.Event()
            #: A second field drawn in the same march, and its transfer functions.
            self.second_array = None
            self.second_functions = None
            self._second = (None, None)
            #: The last frame's parts, in ms.
            self.timings = {}

        @property
        def waiting(self):
            """Whether a still frame is being marched on a thread now (nothing new to
            draw until it is done)."""
            worker = self._worker
            return worker is not None and worker[0].is_alive()

        # -- what a subclass says ----------------------------------------------------

        def fields_of(self, dataset):
            """The names of the fields ``dataset`` holds that can be drawn."""
            raise NotImplementedError

        def make_renderer(self, dataset, name, second):
            """A renderer of ``dataset``'s field ``name`` (and ``second``, or None)."""
            raise NotImplementedError

        # -- the rest ----------------------------------------------------------------

        def _fields(self, data, name, second):
            """``(name, second)`` the renderer of ``data`` draws (``name`` and ``second``
            as asked, the first field when no name is), or None."""
            if not isinstance(data, self.data_type) or data.dataset is None:
                return None
            fields = self.fields_of(data.dataset)
            name = name or (fields[0] if fields else None)
            if name not in fields:
                return None
            second = second if self.takes_second and second in fields else None
            return name, (None if second == name else second)

        def prepare(self, data, name=None, second=None):
            """Make the renderer of ``data`` (a data object of ``data_type``) for field
            ``name`` (the first, if None) and ``second`` now, on this thread, for the
            mapper that will draw it to ``adopt`` (see the module): ``(renderer, name,
            second)``, or None where none is made (no such field, or a mapper whose
            renderer cannot be handed over)."""
            fields = self._fields(data, name, second)
            if fields is None or not self.keeps_renderers:
                return None
            return (self.make_renderer(data.dataset, *fields), *fields)

        def adopt(self, dataset, renderer, name, second):
            """Draw ``dataset``'s fields ``name`` and ``second`` with ``renderer`` (made
            by ``prepare``, on another thread) rather than making one. Ignored by a
            mapper whose renderer cannot be handed over (``keeps_renderers``)."""
            if not self.keeps_renderers:
                return
            key = (id(dataset), name, second)
            if self._made == key and self.tack is not None:
                return
            self._stop_worker()
            self.tack = renderer
            self._made = key
            self._table = (None, None, None, None)
            self._second = (None, None)

        def _renderer(self):
            data = self.GetInputDataObject(0, 0)
            fields = self._fields(data, self.GetArrayName() or None, self.second_array)
            if fields is None:
                return None
            name, second = fields
            key = (id(data.dataset), name, second)
            if self._made != key:
                self._stop_worker()
                self.tack = None                  # the old one goes before the new is made
                self.tack = self.make_renderer(data.dataset, name, second)
                self._made = key
                self._table = (None, None, None, None)
                self._second = (None, None)
            return self.tack

        def _second_table(self):
            """The second field's ``(table, lo, hi)``, from ``second_functions``."""
            color, opacity = self.second_functions
            key = (color.GetMTime(), opacity.GetMTime(), self.table_size, self._made)
            if self._second[0] != key:
                lo = min(color.GetRange()[0], opacity.GetRange()[0])
                hi = max(color.GetRange()[1], opacity.GetRange()[1])
                table = self.tack.table(color, opacity, lo, hi, self.table_size)
                self._second = (key, (table, lo, hi))
            return self._second[1]

        def _functions(self, volume):
            prop = volume.GetProperty()
            color, opacity = prop.GetRGBTransferFunction(0), prop.GetScalarOpacity(0)
            key = (color.GetMTime(), opacity.GetMTime(), self.table_size, self._made)
            if self._table[0] != key:
                lo = min(color.GetRange()[0], opacity.GetRange()[0])
                hi = max(color.GetRange()[1], opacity.GetRange()[1])
                self._table = (key, self.tack.table(color, opacity, lo, hi, self.table_size),
                               lo, hi)
            return self._table[1:]

        def RenderImage(self, renderer, volume):
            t0 = time.perf_counter()
            if self._renderer() is None:
                return
            w, h = self.GetDepthSize()
            depth = None
            if w > 0:
                depth = np.asarray(self.GetDepth()).reshape(h, w)[::-1]       # top row first
            else:
                w, h = renderer.GetSize()
            table, lo, hi = self._functions(volume)
            if self._made[2] is not None:
                if self.second_functions is None:
                    return
                self.tack.second = self._second_table()
            unit = volume.GetProperty().GetScalarOpacityUnitDistance(0)   # finest cells
            moving = renderer.GetRenderWindow().GetDesiredUpdateRate() >= 1.0
            draw = {"sample_distance": self.sample_distance, "jitter": self.still_jitter}
            size = (w, h)
            if moving:
                b = self.tack.bounds
                diagonal = float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]]))
                draw = {"sample_distance": self.interactive_sample_distance,
                        "min_step": diagonal / self.interactive_steps, "jitter": 1.0}
                step = max(round(1.0 / self.interactive_scale), 1)
                if step > 1 and depth is not None:
                    depth = depth[::step, ::step]
                    size = (depth.shape[1], depth.shape[0])
                elif step > 1:
                    size = (max(w // step, 1), max(h // step, 1))
            camera = renderer.GetActiveCamera()
            if self.progressive and not moving and self.background_stills:
                self._background(camera, w, h, table, lo, hi, depth, unit, draw, t0)
                return
            self._stop_worker()
            if self.progressive and not moving:
                self._band(camera, w, h, table, lo, hi, depth, unit, draw, t0)
                return
            self.pending, self._still = False, None
            renderer = self.tack
            if moving and self.interactive_renderer is not None:
                # The same length in the stand-in's cells as in the renderer's.
                renderer = self.interactive_renderer
                unit = unit * self.tack.cell / renderer.cell
            picture = renderer.render(camera, size, table, lo, hi, depth,
                                      unit_distance=unit, aspect=w / h, **draw)
            # VTK's rows start at the bottom. The array is kept until the next frame.
            self._image = np.ascontiguousarray(picture[::-1]).reshape(-1, 4)
            self._image_size = size
            self.SetImage(vtkFloatArray(self._image), size[0], size[1])
            self.timings = {"march_ms": renderer.timings.get("march_ms"),
                            "render_image_ms": 1000 * (time.perf_counter() - t0),
                            "size": size, "moving": moving}

        def _still_key(self, camera, w, h, depth, unit):
            m = camera.GetCompositeProjectionTransformMatrix(w / h, 0, 1)
            return (tuple(m.GetElement(i, j) for i in range(4) for j in range(4)), w, h,
                    self._made, self._table[0], self._second[0], unit,
                    None if depth is None else float(depth.sum()))

        def _show(self, picture, w, h, t0, **timings):
            """``picture`` (bottom row first, ``(h, w, 4)``) as the frame's image."""
            self._image, self._image_size = picture.reshape(-1, 4), (w, h)
            self.SetImage(vtkFloatArray(self._image), w, h)
            self.timings = {"render_image_ms": 1000 * (time.perf_counter() - t0),
                            "size": (w, h), "moving": False, **timings}

        def _reshow(self):
            """The picture shown last, again: VTK's mapper drops its image before each
            ``RenderImage``, so a render that makes no new picture must give it back."""
            if self._image is not None:
                self.SetImage(vtkFloatArray(self._image), *self._image_size)

        def _stop_worker(self):
            """Stop a still frame's thread, if one marches, and wait for it (a round)."""
            worker = self._worker
            if worker is not None:
                self._cancel.set()
                worker[0].join()
                self._cancel.clear()
                self._worker = None

        def _background(self, camera, w, h, table, lo, hi, depth, unit, draw, t0):
            """A still frame marched on a thread (see the module)."""
            key = self._still_key(camera, w, h, depth, unit)
            if self._still is not None and self._still[0] == key and self._still[2] == h:
                self.pending = False                            # made: drawn again
                self._show(self._still[1], w, h, t0, march_ms=0.0, rows=(h, h))
                return
            worker = self._worker
            if worker is not None and worker[1] == key:
                thread, _, holder = worker
                if thread.is_alive():
                    self.pending = True                         # the stand-in stays
                    self._reshow()
                    return
                self._worker = None
                picture = holder.get("picture")
                if picture is None:                             # failed: the stand-in
                    self.pending = False
                    self._reshow()
                    if "error" in holder:
                        from vtkmodules.vtkCommonCore import vtkOutputWindow

                        vtkOutputWindow.GetInstance().DisplayWarningText(
                            f"Tack's still frame failed: {holder['error']!r}")
                    return
                self._still = (key, picture, h)
                self.pending = False
                self._show(picture, w, h, t0, march_ms=holder.get("march_ms"), rows=(h, h),
                           background=True)
                return
            # A new still frame: the stand-in at once, the march on a thread.
            self._stop_worker()
            stand_in = self.interactive_renderer
            if stand_in is not None:
                first = stand_in.render(camera, (w, h), table, lo, hi, depth,
                                        unit_distance=unit * self.tack.cell / stand_in.cell,
                                        aspect=w / h, **draw)
                picture = np.ascontiguousarray(first[::-1], np.float32)
                self._show(picture, w, h, t0, march_ms=stand_in.timings.get("march_ms"),
                           rows=(0, h), stand_in=True)
            self._still = (key, None, 0)
            matrix = camera.GetCompositeProjectionTransformMatrix(w / h, 0, 1)
            fixed = _Fixed([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
            depth = None if depth is None else np.array(depth, np.float32)
            table = np.array(table)
            tack_renderer, cancel, holder = self.tack, self._cancel, {}
            options = {**draw, **self.still_options}

            def march():
                try:
                    picture = tack_renderer.render(fixed, (w, h), table, lo, hi, depth,
                                                   unit_distance=unit, aspect=w / h,
                                                   stop=cancel.is_set, **options)
                    if not cancel.is_set():
                        holder["picture"] = np.ascontiguousarray(picture[::-1], np.float32)
                        holder["march_ms"] = tack_renderer.timings.get("march_ms")
                except Exception as e:                           # shown at the next render
                    holder["error"] = e

            thread = threading.Thread(target=march, name="tack-still", daemon=True)
            self._worker = (thread, key, holder)
            self.pending = True
            thread.start()

        def _band(self, camera, w, h, table, lo, hi, depth, unit, draw, t0):
            """The next band of a progressive still frame (see the module)."""
            key = self._still_key(camera, w, h, depth, unit)
            if self._still is None or self._still[0] != key:
                stand_in = self.interactive_renderer
                if stand_in is not None:
                    # A still frame starts from the stand-in at full size, shown at
                    # once (tens of ms); the renderer's bands then replace it.
                    first = stand_in.render(camera, (w, h), table, lo, hi, depth,
                                            unit_distance=unit * self.tack.cell / stand_in.cell,
                                            aspect=w / h, **draw)
                    picture = np.ascontiguousarray(first[::-1], np.float32)
                    self._still = (key, picture, 0)
                    self.pending = True
                    self._image, self._image_size = picture.reshape(-1, 4), (w, h)
                    self.SetImage(vtkFloatArray(self._image), w, h)
                    self.timings = {"march_ms": stand_in.timings.get("march_ms"),
                                    "render_image_ms": 1000 * (time.perf_counter() - t0),
                                    "size": (w, h), "moving": False, "rows": (0, h),
                                    "stand_in": True}
                    return
                self._still = (key, self._base(w, h), 0)
            key, picture, done = self._still
            march_ms = 0.0
            # Small bands until the part's time is up: a row costs what the volume
            # behind it does (empty sky next to nothing, the plume ten times more),
            # so the time is measured, not predicted.
            rows = max(-(-h // max(self.bands, 1)), 16)
            start = time.perf_counter()
            yield_when, first = self.yield_when, done
            while done < h and 1000 * (time.perf_counter() - start) < self.part_ms:
                if yield_when is not None and done > first and yield_when():
                    break                                    # at least a band a render
                end = min(h, done + rows)
                band = self.tack.render(_Band(camera, done, end, h), (w, end - done), table,
                                        lo, hi, None if depth is None else depth[done:end],
                                        unit_distance=unit, aspect=w / h, **draw)
                march_ms += self.tack.timings.get("march_ms", 0.0)
                picture[h - end:h - done] = band[::-1]       # VTK's rows: bottom first
                done = end
            self._still = (key, picture, done)
            self.pending = done < h
            self._image, self._image_size = picture.reshape(-1, 4), (w, h)
            self.SetImage(vtkFloatArray(self._image), w, h)
            self.timings = {"march_ms": march_ms,
                            "render_image_ms": 1000 * (time.perf_counter() - t0),
                            "size": (w, h), "moving": False, "rows": (done, h)}

        def _base(self, w, h):
            """What a progressive still frame starts from: the last picture (a moving
            one, mostly), scaled to ``w`` by ``h``, bottom row first; else nothing."""
            if self._image is None:
                return np.zeros((h, w, 4), np.float32)
            sw, sh = self._image_size
            last = self._image.reshape(sh, sw, 4)
            rows = (np.arange(h) * sh) // h
            cols = (np.arange(w) * sw) // w
            return np.ascontiguousarray(last[rows][:, cols], np.float32)

    return TackVolumeMapperBase


class _Fixed:
    """A camera's projection as a fixed matrix (rows of 4): what a thread marches with,
    where VTK's camera may move meanwhile."""

    def __init__(self, rows):
        self.rows = rows

    def GetCompositeProjectionTransformMatrix(self, aspect, near, far):
        from vtkmodules.vtkCommonMath import vtkMatrix4x4

        out = vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                out.SetElement(i, j, self.rows[i][j])
        return out


class _Band:
    """A camera that sees rows ``first`` to ``end`` (from the top) of what ``camera``
    sees in a picture ``rows`` high: its projection narrowed to them, so a march of a
    picture ``end - first`` rows high draws just those rows."""

    def __init__(self, camera, first, end, rows):
        self.camera, self.first, self.end, self.rows = camera, first, end, rows

    def GetCompositeProjectionTransformMatrix(self, aspect, near, far):
        from vtkmodules.vtkCommonMath import vtkMatrix4x4

        m = self.camera.GetCompositeProjectionTransformMatrix(aspect, near, far)
        # The band's y in [-1, 1] is the full picture's y in [bottom, top].
        scale = (self.end - self.first) / self.rows
        centre = 1.0 - (self.first + self.end) / self.rows
        narrow = vtkMatrix4x4()
        narrow.SetElement(1, 1, 1.0 / scale)
        narrow.SetElement(1, 3, -centre / scale)
        out = vtkMatrix4x4()
        vtkMatrix4x4.Multiply4x4(narrow, m, out)
        return out
