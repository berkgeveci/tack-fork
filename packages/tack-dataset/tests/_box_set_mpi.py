# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_box_set``'s check under MPI: ``mpiexec -n 3 python _box_set_mpi.py [device]``.
Each rank holds a share of each level's boxes (dealt in turn, or to every rank but
the last); over its box set, ``threshold``, ``cell_centers`` and ``magnitude`` give
on every rank what its boxes give one by one, and the cells ``threshold`` keeps over
the ranks are one process's; ``subdivide``, the first filter of a hierarchy, returns
on a rank without boxes too. Rank 0 prints ``ok`` for each case or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_box_set as case
from mpi4py import MPI
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack import communication as tc


def shared(world, d, deal):
    levels = []
    for level, h in zip(case.SPECS[d], (1.0, 0.5, 0.25)):
        made = [case._with_vectors(image(lo, cells, h)) for lo, cells in level]
        if deal == "cards":
            mine = made[world.rank::world.size]
        else:                                   # "idle": the last rank holds none
            mine = (np.array_split(np.arange(len(made)), world.size - 1)[world.rank]
                    if world.rank < world.size - 1 else [])
            mine = [made[i] for i in mine]
        levels.append(mine)
    return amr_of(levels, [2, 2], world=world)


def main():
    comm = MPI.COMM_WORLD
    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    world = tc.World(comm)
    for d in (2, 3):
        alone = case.hierarchy(d)
        expected = td.threshold(alone, "c", 1.0, 3.5).num_cells
        for deal in ("cards", "idle"):
            # Subdivision first, on a hierarchy nothing has made a box set of: a rank
            # without boxes makes its empty part without the box set's gather, with
            # the others' fields (each cell's level), and the ranks' cells are one
            # process's.
            fresh = shared(world, d, deal)
            sub = next(iter(td.subdivide(fresh, 2, fields=[], level_field=True)))
            assert sub.fields["level"].values.numpy().shape == (sub.num_cells,)
            assert comm.allreduce(sub.num_cells) == td.subdivide(alone, 2, fields=[]).num_cells
            # A field only rank 0's boxes have: where another rank has boxes, its error is
            # raised on every rank, none left waiting in the gather of the ranks'
            # layouts; where no other has any, every rank's part has it.
            partial = shared(world, d, deal)
            if world.rank == 0:
                for _, box in partial:
                    box.fields["t"] = td.Field(td.Constant(box), box.fields["c"].values)
            held = len(list(partial)) if world.rank else 0
            if comm.allreduce(held):
                try:
                    td.subdivide(partial, 1, fields=["t"])
                except KeyError:
                    pass
                else:
                    raise AssertionError("subdivide of a field rank 0 alone has did not fail")
            else:
                assert "t" in next(iter(td.subdivide(partial, 1, fields=["t"]))).fields
            # A box set made once is this rank's after: one rank asking for it with
            # level_field (its own check of the clash) waits for no other.
            cached = shared(world, d, deal)
            cached.box_set([])
            if world.rank == 0:
                cached.box_set([], level_field=True)
            comm.Barrier()
            # A field added to every box after the box set was made: a filter's ranks say
            # what their boxes have now, so a rank without boxes makes it too.
            for _, box in cached:
                box.fields["temp"] = td.Field(td.H1(box), box.fields["p"].values)
            assert "temp" in next(iter(td.mask_points(cached, 1, fields="temp"))).fields
            # A point field and a cell field of one name travel between ranks (the
            # schema is plain data) and are told apart.
            both = shared(world, d, deal)
            for _, box in both:
                box.fields[("p", td.Constant)] = td.Field(td.Constant(box),
                                                          box.fields["c"].values)
            kept = next(iter(td.mask_points(both, 1, fields=("p", td.H1)))).fields
            assert [k if isinstance(k, str) else k[0] for k in kept] == ["p"]
            for run in (lambda h: td.mask(h, 1), lambda h: td.subdivide(h, 1)):
                kinds = {type(f.space).__name__ for k, f in
                         next(iter(run(both))).fields.items() if (k if isinstance(
                             k, str) else k[0]) == "p"}
                assert kinds == {"Constant", "H1"}, kinds
            amr = shared(world, d, deal)
            boxes = [box for _, box in amr]
            out = td.threshold(amr, "c", 1.0, 3.5)
            assert isinstance(out, td.PartitionedDataSet) and len(list(out)) == 1
            mine = next(iter(out))
            parts = [td.threshold(b, "c", 1.0, 3.5) for b in boxes]
            assert mine.num_cells == sum(p.num_cells for p in parts)
            if parts:
                np.testing.assert_array_equal(
                    mine.positions(), np.concatenate([p.positions() for p in parts]))
            centers = td.cell_centers(amr).values.numpy().reshape(-1, 3)
            lengths = td.magnitude(amr, "v").values.numpy()
            if boxes:
                np.testing.assert_array_equal(centers, np.concatenate(
                    [td.cell_centers(b).values.numpy().reshape(-1, 3) for b in boxes]))
                np.testing.assert_array_equal(lengths, np.concatenate(
                    [td.magnitude(b, "v").values.numpy() for b in boxes]))
            else:
                assert len(centers) == 0 and len(lengths) == 0
            # Back onto each rank's boxes, and each kept cell's level.
            moved = amr.with_field("speed", td.magnitude(amr, "v"))
            for (_, box), (_, before) in zip(moved, amr):
                np.testing.assert_array_equal(box.fields["speed"].values.numpy(),
                                              td.magnitude(before, "v").values.numpy())
            levels = next(iter(td.threshold(amr, "c", 1.0, 3.5, level_field=True)))
            assert levels.fields["level"].values.numpy().shape == (mine.num_cells,)
            # Contour and slice: each rank's cut is its own boxes' cuts, the ranks' cells
            # together one process's.
            for name, cut in (("contour", lambda x: td.contour(x, "p", 1.6, fields=["c"])),
                              ("slice", lambda x: td.slice_plane(x, (2.1, 1.7, 1.3),
                                                                 (0.2, 0.3, 1.0),
                                                                 fields=["c"]))):
                if name == "slice" and d == 2:
                    continue
                cuts = next(iter(cut(amr)))
                assert case._cells_by_corners(cuts, ["c"]) == case._appended_cells(
                    [cut(b) for b in boxes], ["c"]), (name, d, deal)
                cells = comm.allreduce(cuts.num_cells)
                assert cells == cut(alone).num_cells, (name, d, deal, cells)
            # Projection of the cell field to points, across box faces (siblings on
            # other ranks through the halo): each box's points one process's, box by box.
            def by_box(hierarchy):
                values = td.project(hierarchy, "c", td.H1).values.numpy()
                out, at = {}, 0
                for level, b in hierarchy:
                    lo = tuple(b.topology.offset)
                    out[(level, lo)] = values[at:at + b.num_points].tolist()
                    at += b.num_points
                return out
            mine_points = by_box(amr)
            every = {}
            for part in comm.allgather(mine_points):
                every.update(part)
            assert every == by_box(alone), (d, deal)
            # Gradients at the points, across box faces (siblings' points or corner
            # gradients on other ranks through the halo): one process's, box for box.
            def at_points(hierarchy):
                values = td.gradients(hierarchy, "p", at="points").values.numpy()
                out, at = {}, 0
                for level, b in hierarchy:
                    out[(level, tuple(b.topology.offset))] = values[
                        at:at + b.num_points].tolist()
                    at += b.num_points
                return out
            every = {}
            for part in comm.allgather(at_points(amr)):
                every.update(part)
            assert every == at_points(alone), (d, deal)
            # With a ghost layer, the halo's windows are around each receiver's stored
            # (grown) box: gradients at points and projections over the ranks are one
            # process's, ghost points too.
            grown, grown_alone = td.ghost_cells(amr, 1), td.ghost_cells(alone, 1)
            for run in (lambda h: td.gradients(h, "p", at="points").values.numpy(),
                        lambda h: td.project(h, "c", td.H1).values.numpy()):
                def per_box(h, run=run):
                    values, out, at = run(h), {}, 0
                    for level, b in h:
                        out[(level, tuple(b.topology.offset))] = values[
                            at:at + b.num_points].tolist()
                        at += b.num_points
                    return out
                every = {}
                for part in comm.allgather(per_box(grown)):
                    every.update(part)
                theirs = per_box(grown_alone)
                for key, values in every.items():
                    np.testing.assert_allclose(values, theirs[key], rtol=1e-5, atol=1e-5,
                                               err_msg=str((d, deal, key)))
            # The grown box set: every rank's together one process's (each point's
            # position and values, and each cell's marks and value, sorted).
            def grown_rows(hierarchy, gather):
                g = hierarchy.box_set(layers=1)
                points = np.column_stack([g.positions(), g.fields["p"].values.numpy(),
                                          g.ghosts.points.numpy()])
                cells = np.column_stack([g.fields["c"].values.numpy(),
                                         g.ghosts.cells.numpy()])
                if gather:
                    points = np.concatenate(comm.allgather(points))
                    cells = np.concatenate(comm.allgather(cells))
                return (points[np.lexsort(points.T[::-1])], cells[np.lexsort(cells.T[::-1])])
            ours, theirs = grown_rows(amr, True), grown_rows(alone, False)
            for a, b in zip(ours, theirs):
                np.testing.assert_array_equal(a, b)
            # Gradients at the cells: each rank's boxes' own.
            grads = td.gradients(amr, "p").values.numpy()
            mine_boxes = [b for _, b in amr]
            if mine_boxes:
                np.testing.assert_array_equal(grads, np.concatenate(
                    [td.gradients(b, "p").values.numpy() for b in mine_boxes]))
            else:
                assert len(grads) == 0
            # The cuts: each rank's dataset its boxes' cells, together one process's (the
            # hierarchy's boundary too, its neighbours on other ranks counting).
            for cut in (lambda h: td.clip(h, "p", 1.2, fields=[]),
                        lambda h: td.isovolume(h, "p", 0.9, 1.7, fields=[]),
                        lambda h: td.extract_surface(h, fields=[]),
                        lambda h: td.extract_surface(h, fields=[], each_box=True)):
                piece = cut(amr)
                piece = piece if hasattr(piece, "num_cells") else next(iter(piece))
                assert comm.allreduce(piece.num_cells) == cut(alone).num_cells, (d, deal)
            # integrate: every rank's sums added, one process's; extract_geometry's
            # cells, every rank's together.
            ours, theirs = td.integrate(amr, ["c", "p"]), td.integrate(alone, ["c", "p"])
            assert abs(ours.measure - theirs.measure) <= 1e-9 * theirs.measure, (d, deal)
            for name in ("c", "p"):
                assert np.allclose(ours.values[name], theirs.values[name], rtol=1e-5)
            sphere = td.implicit.Sphere((2.0, 2.0, 0.5), 1.8)
            piece = td.extract_geometry(amr, sphere, fields=[])
            piece = piece if hasattr(piece, "num_cells") else next(iter(piece))
            assert (comm.allreduce(piece.num_cells)
                    == td.extract_geometry(alone, sphere, fields=[]).num_cells), (d, deal)
            # finite_differences (order 4, two ghost layers from other ranks' boxes):
            # each box's points one process's.
            def differences(hierarchy):
                values = td.finite_differences(hierarchy, "p", order=4).values.numpy()
                out, at = {}, 0
                for level, b in hierarchy:
                    out[(level, tuple(b.topology.offset))] = values[
                        at:at + b.num_points].tolist()
                    at += b.num_points
                return out
            every = {}
            for part in comm.allgather(differences(amr)):
                every.update(part)
            assert every == differences(alone), (d, deal)
            total = comm.allreduce(mine.num_cells)
            assert total == expected, (d, deal, total, expected)
            if comm.rank == 0:
                print(f"ok: {d}D, {deal}, {comm.size} ranks, {total} cells kept", flush=True)


if __name__ == "__main__":
    main()
