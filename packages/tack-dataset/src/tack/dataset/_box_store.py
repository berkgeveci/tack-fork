# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""PROTOTYPE: a hierarchy kept as a table of boxes, its ``DataSet``s made when asked for.

One process, one device, axis-aligned image boxes of one element type, origin, unit
and time. ``Store`` holds the box rows (host) and one array a field and kind of mark
(device). ``StoredPieces`` is a level's ``PartitionedDataSet``: a box is made the
first time it is asked for, and kept, so an edit of it lasts. What reads the table
asks ``store_of(amr)`` first: the boxes made so far still hold the table's arrays."""

import itertools

import numpy as np

import tack
from tack import arrays
from tack.dataset import _box_pairs, ids
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts
from tack.dataset.partitioned import PartitionedDataSet
from tack.dataset.spaces import H1, Constant
from tack.dataset.topology import StructuredTopology


class Store:
    """``boxes``: each level's ``(n, 2, 3)``; ``origins``: each box's corner, ``spacing``
    each level's; ``fields``: ``(name, "cells" or "points", array, unit)``."""

    def __init__(self, boxes, d, origins, spacing, dtype, device, fields=(), id_dtype=None):
        self.d, self.dtype, self.device = d, dtype, device
        self.boxes = boxes
        self.level_starts = np.concatenate([[0], np.cumsum([len(b) for b in boxes])])
        every = np.concatenate(boxes)
        self.span = np.ones((len(every), 3), np.int64)
        self.span[:, :d] = every[:, 1, :d] - every[:, 0, :d]
        points = self.span.copy()
        points[:, :d] += 1
        self.point_dims = points
        self.starts = {on: np.concatenate([[0], np.cumsum(n.prod(axis=1))]).astype(np.int64)
                       for on, n in (("cells", self.span), ("points", points))}
        self.every, self.origins, self.spacing = every, origins, spacing
        self.level_of = np.repeat(np.arange(len(boxes)), [len(b) for b in boxes])
        self.fields = list(fields)
        self.marks = None
        self.id_dtype = id_dtype or tack.i32
        self.made = {}                          # box -> (its DataSet, its values)

    def rows(self):
        return np.concatenate([self.origins, self.spacing[self.level_of],
                               self.point_dims.astype(np.float64)], axis=1)

    def _views(self, level):
        """A level's boxes' views of each field, and of each kind of mark, and its first."""
        a, b = int(self.level_starts[level]), int(self.level_starts[level + 1])
        starts = {on: v[a:b + 1].tolist() for on, v in self.starts.items()}
        return ([whole._row_views(starts[on]) for _, on, whole, _ in self.fields],
                [self.marks[on]._row_views(starts[on]) for on in ("cells", "points")], a)

    def _one_view(self, whole, on, k):
        return whole[int(self.starts[on][k]):int(self.starts[on][k + 1])]

    def box(self, k, every=None):
        kept = self.made.get(k)
        if kept is not None:
            return kept[0]
        d = self.d
        dims = tuple(self.point_dims[k].tolist())
        size = max(int(np.prod(dims)), 12 * int(self.span[k].prod()))
        topology = StructuredTopology._assembled(
            dims[:d], tuple(self.every[k, 0, :d].tolist()), ids.choose(self.id_dtype, size),
            self.device._backend)
        coordinates = arrays.UniformCoordinates._assembled(
            dims, tuple(self.origins[k].tolist()),
            tuple(self.spacing[self.level_of[k]].tolist()), self.dtype, self.device)
        held, views = [], []
        for e, (name, on, whole, unit) in enumerate(self.fields):
            view = every[0][e][k - every[2]] if every else self._one_view(whole, on, k)
            space = Constant(topology) if on == "cells" else H1(topology)
            held.append((name, Field._assembled(space, view, unit)))
            views.append(view)
        marks = Ghosts._assembled(*(
            every[1][i][k - every[2]] if every else self._one_view(self.marks[on], on, k)
            for i, on in enumerate(("cells", "points"))))
        out = DataSet._assembled(topology, Field._assembled(H1(topology), coordinates, None),
                                 held, marks)
        self.made[k] = (out, [f for _, f in held], views, marks)
        return out

    def intact(self):
        """Whether every box made still holds the table's fields and marks."""
        return all(box._ghosts is marks and not box._ghosts_lost
                   and len(box._fields._entries) == len(fields)
                   and all(e[1] is f and f.values is v
                           for e, f, v in zip(box._fields._entries, fields, views))
                   for box, fields, views, marks in self.made.values())


class StoredPieces(PartitionedDataSet):
    """A level's boxes, each made when it is asked for."""

    def __init__(self, store, level, world):
        self._store, self.world = store, world
        self._level = level
        self._first = int(store.level_starts[level])
        self._count = len(store.boxes[level])

    @property
    def _partitions(self):
        return tuple(self)

    def __len__(self):
        return self._count

    def __iter__(self):
        # The first alone (many ask only for it); a walk past it makes the level's views.
        store, every = self._store, None
        for k in range(self._first, self._first + self._count):
            if every is None and k > self._first and k not in store.made:
                every = store._views(self._level)
            yield store.box(k, every)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self._store.box(self._first + k)
                         for k in range(*index.indices(self._count)))
        k = index + self._count if index < 0 else index
        if not 0 <= k < self._count:
            raise IndexError(index)
        return self._store.box(self._first + k)


def store_of(amr):
    """``amr``'s table, or None where it has none or a box of it was edited."""
    store = amr.__dict__.get("_store")
    return store if store is not None and store.intact() else None


def mark(amr, store):
    """``amr._with_marks`` of a table whose boxes were given no marks."""
    from tack.dataset.amr import _mark

    d = store.d
    wholes = {on: tack.zeros(int(store.starts[on][-1]), tack.u8) for on in store.starts}
    for level, boxes in enumerate(store.boxes):
        if not len(boxes):
            continue
        level_ids = tack.array(np.arange(len(boxes), dtype=np.int64))
        a = int(store.level_starts[level])
        starts = {on: tack.array(store.starts[on][a:a + len(boxes)]) for on in store.starts}
        for bit, on, other, closed, lower in amr._covers(level):
            found = _box_pairs.pairs(boxes, other, d, closed)
            _mark(wholes[on], bit, found, d, closed, lower, level_ids, starts[on])
    store.marks = wholes


class _TableGroups:
    """``amr_ghosts._Groups`` of a table: one group, read off the rows."""

    def __init__(self, amr, store, levels):
        import tack.communication as tc

        self.store = store
        self.blocks = tc.Blocks([store.device], amr.world)
        g, = self.blocks.local
        self.group = [np.full(len(b), g, np.int64) for b in store.boxes]
        at = store.level_starts
        self.cell_base = [store.starts["cells"][at[k]:at[k + 1]] for k in range(len(store.boxes))]
        self.point_base = [store.starts["points"][at[k]:at[k + 1]]
                           for k in range(len(store.boxes))]


def hierarchy(cls, store, ratios, world, domain=None, added=None):
    """The ``AMRDataSet`` of a table: checked as the constructor checks one, the boxes'
    parts being alike by construction."""
    amr = cls.__new__(cls)
    amr.world, amr.dimension = world, store.d
    amr.ratios = amr._ratios(ratios, len(store.boxes))
    amr._boxes, amr._first = store.boxes, [0] * len(store.boxes)
    amr._extents = [b.copy() for b in store.boxes]
    amr._added = added or [np.zeros(len(b), bool) for b in store.boxes]
    amr.layers, amr._fills, amr._mixed_axis_units = 0, None, None
    amr.domain = amr._domain(domain)
    with store.device:
        amr._check_nesting()
        mark(amr, store)
    amr._image_lattice = (store.spacing[0], store.origins[0] - store.every[0, 0] * store.spacing[0])
    amr._store = store
    amr.levels = tuple(StoredPieces(store, k, world) for k in range(len(store.boxes)))
    return amr


def from_leaf_table(cls, leaves, d, origin, spacing, fields, ratios, dtype, device, world):
    """``from_leaves`` of a table: ``leaves`` each level's box rows, ``spacing`` level
    0's, ``fields`` ``(name, on, array, unit)``, the leaves' values end to end."""
    from tack.algorithms.copy import copy_with_offset
    from tack.dataset._amr_leaves import completed
    from tack.dataset.algorithms.amr_ghosts import _average_level

    ratios3 = [tuple([r] * 3 if np.isscalar(r) else r) for r in ratios]
    levels = completed(leaves, [np.zeros(len(b), np.int64) for b in leaves], ratios3, d)
    boxes, added = [v.boxes for v in levels], [v.added for v in levels]
    scale = np.cumprod(np.concatenate([np.ones((1, 3)), np.asarray(ratios3, float)]), axis=0)
    spacings = np.asarray(spacing, np.float64) / scale
    origins = np.concatenate([np.asarray(origin) + b[:, 0] * h for b, h in zip(boxes, spacings)])
    store = Store(boxes, d, origins, spacings, dtype, device)
    with device:
        for name, on, given, unit in fields:
            whole, at = tack.empty((int(store.starts[on][-1]),), given.dtype), 0
            for level, mine in enumerate(leaves):   # a level's leaves come first: one run
                a = int(store.level_starts[level])
                n = int(store.starts[on][a + len(mine)] - store.starts[on][a])
                if n:
                    copy_with_offset(given[at:at + n], whole, int(store.starts[on][a]), n)
                at += n
            store.fields.append((name, on, whole, unit))
    amr = hierarchy(cls, store, ratios, world, added=added)
    groups = _TableGroups(amr, store, None)
    for level in range(len(boxes) - 2, -1, -1):
        if added[level].any():
            for _, on, whole, _ in store.fields:
                floating = tack.arrays.dtype_of(whole).numpy_dtype.kind == "f"
                _average_level(amr, groups, level, "points" if on == "points" else
                               "average" if floating else "first", whole, whole.dtype,
                               onto=added[level])
    return amr


def from_leaf_boxes(cls, given, ratios, world):
    """``from_leaf_table`` of leaves given as ``DataSet``s, as ``from_leaves`` takes them
    (alike in type, unit, origin and fields: not checked in this prototype)."""
    from tack.dataset.box_set import _image_rows, _kind

    every = [box for pieces in given for box in pieces]
    rows, cells = _image_rows(every, 3)
    lows = np.array([box.topology.offset for box in every], np.int64).reshape(-1, 3)
    boxes = np.stack([lows, lows + cells], axis=1)
    at = np.concatenate([[0], np.cumsum([len(p) for p in given])])
    first = every[0]
    fields = []
    for name, field in first.fields.entries():
        values = [box.fields[name].values for box in every]
        joined = arrays._joined_view(values)
        fields.append((name, _kind(field), joined if joined is not None else tack.concat(values),
                       field.unit))
    level0 = rows[0, 3:6] * np.prod(np.asarray(
        [[r] * 3 if np.isscalar(r) else r for r in ratios[:next(
            k for k, p in enumerate(given) if p)]], float).reshape(-1, 3), axis=0)
    return from_leaf_table(cls, [boxes[a:b] for a, b in itertools.pairwise(at)], 3,
                           rows[0, 0:3] - lows[0] * rows[0, 3:6], level0, fields, ratios,
                           first.dtype, first.device, world)
