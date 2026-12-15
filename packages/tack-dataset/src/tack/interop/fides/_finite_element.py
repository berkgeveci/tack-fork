# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A partition of Fides' finite-element IR (``cell_set/type: "cell_blocks"``) as a Tack
``DataSet``: Fides' ``docs/dev/finite-element.md``, "The IR".

Cells come in blocks of one shape, numbered block after block; each block's rows
are the topology's (``UnstructuredTopology.from_cell_blocks``), and a field's
per-block values are its values without a copy (``cell_block_values``). Fields
are in spaces: ``H1`` (its values held by points and, above order 1, a dof table
per block), ``L2`` (per-block values, of one order or an order per cell),
``constant`` and ``cells`` (a value per cell), ``points`` (a value per point).

What is copied: cells' ghost marks and global ids when the blocks have their own
(Tack keeps one array over the cells), an order per cell, an ``H1`` field's dof
tables when there are several blocks (Tack keeps one table), a set's cells (by
index in the topology rather than in their block), and a descriptor's values
where a slot needs stored ids (a block's rows, a dof table)."""

import numpy as np

import tack

from . import _descriptors as arrays
from ._tree import shared

#: Fides' cell shapes by the names of Tack's shape classes.
_SHAPES = {"line": "Line", "triangle": "Triangle", "quad": "Quad", "tetrahedron": "Tetra",
           "hexahedron": "Hexahedron", "wedge": "Wedge", "pyramid": "Pyramid"}


def _ids(tree, key):
    """The point ids or indices at ``key`` as a flat i32 or i64 array: a leaf's memory, a
    descriptor's values computed (a slot that needs them stored)."""
    if arrays.is_descriptor(tree, key):
        host = arrays.host(tree, key).reshape(-1)
        owner = tree.owner if arrays.slice_of(tree[key]) is not None else None
    else:
        host, owner = tree.host(key).reshape(-1), tree.owner
    if host.dtype not in (np.int32, np.int64):
        host, owner = host.astype(np.int64), None
    return shared(host, owner)


def _blocks(tree):
    """``(shapes, rows, cells)``: each block's shape class, its rows (flat point ids)
    and ``(first cell, count)``; a block without cells has an empty entry."""
    from tack.dataset import shapes

    names, rows, cells = [], [], []
    first = 0
    for block in tree.children("cell_set/cell_blocks"):
        name = block.string("shape")
        if name not in _SHAPES:
            raise NotImplementedError(f"a block of {name!r} cells")
        shape = getattr(shapes, _SHAPES[name])
        if block.has("connectivity"):
            ids = _ids(block, "connectivity")
        else:
            ids = tack.empty((0,), tack.i64, device="cpu")
        count = tack.arrays.size_of(ids) // shape.NUM_POINTS
        names.append(shape)
        rows.append(ids)
        cells.append((first, count))
        first += count
    return names, rows, cells


def _per_cell(blocks, cells, key, dtype):
    """One array over every cell from the blocks' ``key`` (absent: zeros), or ``None``
    where no block has one. Copied: the blocks' arrays are gathered."""
    if not any(b.has(key) for b in blocks):
        return None
    parts = [np.asarray(arrays.host(b, key)).reshape(-1) if b.has(key) else None
             for b in blocks]
    kind = next(p.dtype for p in parts if p is not None)
    return tack.array(np.concatenate([p if p is not None else np.zeros(n, kind)
                                      for p, (_, n) in zip(parts, cells, strict=True)]))


def to_dataset(tree, dtype):
    """One finite-element partition as a Tack ``DataSet``."""
    from tack.dataset import DataSet, UnstructuredTopology
    from tack.dataset.ghosts import Ghosts, hidden_by_points
    from tack.dataset.global_ids import GlobalIds

    positions = arrays.array(tree["coordinate_system"], "values", dtype)
    num_points = tack.arrays.size_of(positions)
    shapes_, rows, cells = _blocks(tree)
    if not shapes_:
        topology = UnstructuredTopology([], [0], [], num_points=num_points)
    else:
        topology = UnstructuredTopology.from_cell_blocks(list(zip(shapes_, rows, strict=True)),
                                                         num_points=num_points)
    data = DataSet(topology, positions, dtype=dtype or tack.arrays.dtype_of(positions))
    blocks = tree.children("cell_set/cell_blocks")
    marks = {}
    if tree.has("ghosts/points"):
        marks["points"] = arrays.array(tree, "ghosts/points")
    cell_marks = _per_cell(blocks, cells, "ghosts", None)
    if cell_marks is not None:
        marks["cells"] = cell_marks
    if marks:
        data.ghosts = hidden_by_points(topology, Ghosts(**marks))
    ids = {}
    if tree.has("global_ids/points"):
        ids["points"] = arrays.array(tree, "global_ids/points")
    cell_ids = _per_cell(blocks, cells, "global_ids", None)
    if cell_ids is not None:
        ids["cells"] = cell_ids
    if ids:
        data.global_ids = GlobalIds(**ids)
    if tree.has("geometry"):
        data.geometry = _field(data, tree["geometry"], cells, dtype, "the geometry")
    for field in tree.children("fields"):
        name = field.string("name")
        data.fields[name] = _field(data, field, cells, dtype, repr(name))
    for s in tree.children("sets"):
        data.sets[s.string("name")] = _set(data, s, cells)
    return data


def _field(data, field, cells, dtype, what):
    """One IR field (or the geometry) as a Tack ``Field`` of ``data``."""
    import tack.dataset as td
    from tack.dataset._cell_blocks import cell_block_values

    family = field.string("space/family")
    order = field.value("space/order", 1)
    basis = field.string("space/basis")
    unit = field.string("units")
    if basis == "nodal":
        raise NotImplementedError(f"{what}: a nodal basis given by its nodes is not read yet "
                                  "(Tack's spaces are on its own bases)")
    if field.string("space/node_order", "tack") != "tack":
        raise NotImplementedError(f"{what}: dof-table rows in "
                                  f"{field.string('space/node_order')!r} node order")
    blocks = field.children("cell_blocks")
    if blocks and len(blocks) != len(cells):
        raise ValueError(f"{what}: {len(blocks)} blocks of values for {len(cells)} blocks of "
                         "cells")
    options = {} if basis is None else {"basis": basis}

    def per_block(key):
        """The blocks' ``key`` as one array over the cells, each block's shared."""
        parts = []
        for b, (_, n) in zip(blocks, cells, strict=True):
            if b.has(key):
                parts.append(arrays.array(b, key, dtype))
            elif n:
                raise ValueError(f"{what}: a block of {n} cells without its {key}")
        kept = [p for p in parts if tack.arrays.size_of(p)]
        if not kept:
            return parts[0] if parts else tack.empty((0,), dtype or tack.f64, device="cpu")
        return cell_block_values(parts, [c for c, b in zip(cells, blocks, strict=True)
                                         if b.has(key)]) if len(parts) > 1 else parts[0]

    if family == "points":
        return td.Field(td.Values(data, "points"), arrays.array(field, "values", dtype), unit)
    if family in ("constant", "cells"):
        space = td.Constant(data) if family == "constant" else td.Values(data, "cells")
        return td.Field(space, per_block("values"), unit)
    if family == "H1":
        values = arrays.array(field, "values", dtype)
        if int(order) == 1:
            return td.Field(td.H1(data, **options), values, unit)
        tables = [_ids(b, "dof_table") for b in blocks if b.has("dof_table")]
        if len(tables) != len([n for _, n in cells if n]):
            raise ValueError(f"{what}: H1 of order {order} needs a dof table on every block "
                             "with cells")
        widths = {tack.arrays.size_of(t) // n for t, (_, n) in zip(tables, cells) if n}
        if len(widths) > 1:
            raise NotImplementedError(f"{what}: dof tables of {sorted(widths)} nodes a cell "
                                      "(Tack keeps one table of one node count)")
        if len(tables) == 1:
            table = tables[0]
        else:                                              # copied: one table
            table = tack.array(np.concatenate([tack.arrays.to_host(t).reshape(-1)
                                               for t in tables]))
        space = td.H1(data, order=int(order), dofs=table, **options)
        return td.Field(space, values, unit)
    if family == "L2":
        layouts = {b.string("layout") for b in blocks if b.has("layout")}
        if len(layouts) > 1:
            raise NotImplementedError(f"{what}: blocks of different layouts {sorted(layouts)}")
        layout = layouts.pop() if layouts else "blocks"
        if order == "per_cell":
            orders = np.concatenate([np.asarray(arrays.host(b, "orders")).reshape(-1)
                                     for b in blocks]) if blocks else np.zeros(0)
            space = td.L2(data, order=tack.array(orders.astype(np.int32)), **options)
        else:
            space = td.L2(data, order=int(order), layout=layout, **options)
        values = per_block("values")
        if tack.arrays.size_of(values) != space.size:
            raise ValueError(f"{what}: {space!r} holds {space.size} values, the blocks "
                             f"{tack.arrays.size_of(values)}")
        return td.Field(space, values, unit)
    raise NotImplementedError(f"{what}: a field of space family {family!r}")


def _set(data, s, cells):
    """One IR set as a Tack ``Set`` of ``data``: a point set's ids; a cell or face set's
    cells by index in their block, made the topology's (copied)."""
    from tack.dataset.sets import Set

    on = s.string("on")
    if on == "points":
        return Set(data, "points", arrays.array(s, "ids"))
    if on not in ("cells", "faces"):
        raise ValueError(f"set {s.string('name')!r} on {on!r}")
    blocks = s.children("cell_blocks")
    picked, sides = [], []
    for b, (first, _) in zip(blocks, cells, strict=True):
        if b.has("cells"):
            picked.append(np.asarray(arrays.host(b, "cells"), np.int64).reshape(-1) + first)
            if on == "faces":
                sides.append(np.asarray(arrays.host(b, "sides"), np.int64).reshape(-1))
    members = np.concatenate(picked) if picked else np.zeros(0, np.int64)
    if on == "cells":
        return Set(data, "cells", members)
    if s.string("side_order", "vtk") != "vtk":
        raise NotImplementedError(f"set {s.string('name')!r}: sides in "
                                  f"{s.string('side_order')!r} order")
    return Set.from_sides(data, members, np.concatenate(sides) if sides else members[:0])
