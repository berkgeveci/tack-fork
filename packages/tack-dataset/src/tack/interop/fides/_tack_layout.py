# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A partition of the tack layout's IR (``geometry``, ``cells`` and ``fields`` in
spaces) as a Tack ``DataSet``: Fides' ``docs/dev/tack-layout.md``, "The IR".

The layout is Tack's own: the geometry is an ``H1`` field (at order 1 its values
are the points; above it, its first ``num_points`` values are, with a dof table
per cell entry), cells are a list of entries (a structured grid, VTK's mixed
cells, or blocks of one shape each), and a field's space says where its values
are. Point-held values (``H1``, ``points``) are one array; cell-held values
(``L2``, ``cells``) come per cell entry and are joined without a copy
(``cell_block_values``).

What is copied: cells' ghost marks and global ids when there are several entries
(Tack keeps one array over the cells), the points' when they are not ``u8`` and
``i64`` or are a descriptor, an AMR box's values where the boxes have ghost layers or
blocked components, an order per cell, an ``H1`` dof table when
there are several entries, and a nodal field's values where ``from_nodal``
converts them."""

import numpy as np

import tack

from . import _descriptors as arrays
from ._tree import scalar_type, shared

#: CGNS's face numbers (less one) of each shape mapped to Tack's local faces, which
#: are VTK's: for each shape, the face with the same corners (CGNS's SIDS, "Unstructured
#: Grid Element Numbering Conventions"; the tests check them against the shapes' face
#: tables). A 2D cell's faces are its edges, which CGNS and VTK number alike.
_CGNS_SIDES = {"Tetra": (3, 0, 1, 2), "Pyramid": (0, 1, 2, 3, 4), "Wedge": (2, 3, 4, 0, 1),
               "Hexahedron": (4, 2, 1, 3, 0, 5), "Triangle": (0, 1, 2), "Quad": (0, 1, 2, 3)}

#: Fides' cell shapes by the names of Tack's shape classes.
_SHAPES = {"line": "Line", "triangle": "Triangle", "quad": "Quad", "tetrahedron": "Tetra",
           "hexahedron": "Hexahedron", "wedge": "Wedge", "pyramid": "Pyramid"}


def is_tack_layout(tree):
    """Whether a partition is the tack layout's (``geometry`` and ``cells``) rather than
    the regular IR's (``coordinate_system`` and ``cell_set``)."""
    return tree.has("geometry") and not tree.has("coordinate_system")


def _ids(tree, key):
    """The ids at ``key`` as a flat i32 or i64 array: a leaf's memory, a descriptor's
    values computed (a slot that needs them stored)."""
    if arrays.is_descriptor(tree, key):
        host = arrays.host(tree, key).reshape(-1)
        owner = tree.owner if arrays.slice_of(tree[key]) is not None else None
    else:
        host, owner = tree.host(key).reshape(-1), tree.owner
    if host.dtype not in (np.int32, np.int64):
        host, owner = host.astype(np.int64), None
    return shared(host, owner)


def _shape(name, what):
    from tack.dataset import shapes

    if name not in _SHAPES:
        raise NotImplementedError(f"{what}: cells of shape {name!r}")
    return getattr(shapes, _SHAPES[name])


#: vtkPolyData's kinds of cells (cells of any size, with offsets), by entry shape.
_POLYDATA = {"poly_vertex": "verts", "polyline": "lines", "polygon": "polys",
             "triangle_strip": "strips"}


class _PolyDataKinds:
    """Polydata entries as the regular IR's ``cell_set`` of kinds, for ``_polydata``."""

    def __init__(self, entries):
        self._kinds = {_POLYDATA[e.string("shape")]: e for e in entries}
        self.owner = entries[0].owner

    def has(self, kind):
        return kind in self._kinds

    def __getitem__(self, kind):
        return self._kinds[kind]


def _reindexed(values, source):
    """Cell values of the entries' cells as the topology's: ``values`` where they are
    the same cells (``source`` ``None``), else picked by ``source`` (copied)."""
    if source is None or values is None:
        return values
    host = np.asarray(tack.arrays.to_host(tack.arrays.materialize(values)))
    picked = np.ascontiguousarray(host[source])
    scalar = scalar_type(picked.dtype)
    return tack.array(picked, scalar if picked.ndim == 1 else tack.vec(picked.shape[1], scalar))


def _topology(entries, num_points):
    """The cells as a Tack topology, each entry's ``(first cell, count)``, and for
    polydata the entries' cell each cell of the topology comes from (``None`` where
    they are the same cells): its strips are triangles, its poly vertices vertices."""
    from tack.dataset import UnstructuredTopology
    from tack.dataset.dataset import grid_topology

    from . import _regular

    entries = [e for e in entries
               if e.string("shape") is not None or _entry_cells(e) > 0]
    if not entries:
        return UnstructuredTopology([], [0], [], num_points=num_points), [], None
    if any(e.string("shape") in _POLYDATA for e in entries):
        if not all(e.string("shape") in _POLYDATA for e in entries):
            raise NotImplementedError("polydata's kinds of cells beside cells of other shapes")
        cells, first = [], 0
        for e in entries:
            n = max(int(np.asarray(e.host("offsets")).size) - 1, 0)
            cells.append((first, n))
            first += n
        topology, source = _regular._polydata(_PolyDataKinds(entries), num_points)
        return topology, cells, source
    kinds = ["structured" if e.has("structured") else
             "mixed" if e.string("shape") == "mixed" else "blocks" for e in entries]
    if ("structured" in kinds or "mixed" in kinds) and len(entries) > 1:
        raise NotImplementedError(f"cells of {len(entries)} entries of kinds "
                                  f"{sorted(set(kinds))}: a grid or mixed cells stand alone")
    if kinds[0] == "structured":
        dims = [int(d) for d in np.asarray(entries[0].value("structured/dims")).reshape(-1)]
        start = [int(s) for s in np.asarray(entries[0].value("structured/start")).reshape(-1)]
        topology = grid_topology(dims, offset=start)
        return topology, [(0, topology.num_cells)], None
    if kinds[0] == "mixed":
        topology = _mixed(entries[0], num_points)
        return topology, [(0, topology.num_cells)], None
    rows, cells, first = [], [], 0
    for i, entry in enumerate(entries):
        shape = _shape(entry.string("shape"), f"cells/{i}")
        ids = (_ids(entry, "connectivity") if entry.has("connectivity")
               else tack.empty((0,), tack.i64, device="cpu"))
        count = tack.arrays.size_of(ids) // shape.NUM_POINTS
        rows.append((shape, ids))
        cells.append((first, count))
        first += count
    return UnstructuredTopology.from_cell_blocks(rows, num_points=num_points), cells, None


def _entry_cells(entry):
    """How many cells an entry without a shape has (its connectivity's values): such an
    entry is a partition's without cells."""
    return int(np.asarray(entry.host("connectivity")).size) if entry.has("connectivity") else 0


def _mixed(entry, num_points):
    """VTK's cells: cell types, offsets and connectivity, shared where their types allow."""
    from tack.arrays import ConstantArray
    from tack.dataset import UnstructuredTopology
    from tack.dataset.shapes import _BY_ID
    from tack.interop.vtk import _small_polygons_as_shapes

    from ._tree import scalar_type

    connectivity = entry.host("connectivity").reshape(-1)
    ids = connectivity.dtype if connectivity.dtype in (np.int32, np.int64) else np.int64
    offsets = entry.host("offsets").reshape(-1)
    owner = entry.owner
    if offsets.dtype != ids:
        offsets, owner_offsets = offsets.astype(ids), None
    else:
        owner_offsets = owner
    if connectivity.dtype != ids:
        connectivity, owner = connectivity.astype(ids), None
    count = offsets.size - 1
    if int(offsets[-1]) != connectivity.size:
        raise ValueError(f"mixed cells of {int(offsets[-1])} points in all, a connectivity "
                         f"of {connectivity.size}")
    if arrays.is_descriptor(entry, "cell_types") and entry.string("cell_types/kind") == "constant":
        value = int(np.asarray(entry.value("cell_types/value")).reshape(-1)[0])
        types, present = ConstantArray(value, count, dtype=tack.u8), {value}
    else:
        host = arrays.host(entry, "cell_types").reshape(-1).astype(np.uint8, copy=False)
        types, present = shared(host, entry.owner), set(np.unique(host).tolist())
    unknown = sorted(present - set(_BY_ID) - {7})
    if unknown:
        raise NotImplementedError(f"VTK cell types {unknown} are not shapes Tack has")
    offsets_t = shared(offsets, owner_offsets)
    if 7 in present:
        types = _small_polygons_as_shapes(types if not isinstance(types, ConstantArray)
                                          else tack.array(np.full(count, 7, np.uint8)), offsets_t)
    return UnstructuredTopology(types, offsets_t, shared(connectivity, owner),
                                num_points=num_points, id_dtype=scalar_type(ids))


def _per_cell(entries, cells, key, source=None):
    """One array over every cell from the entries' ``key`` (absent: zeros), or ``None``
    where no entry has one: an entry's own array where there is one entry, else
    gathered (copied); picked by ``source`` for polydata's cells."""
    if not any(e.has(key) for e in entries):
        return None
    if len(entries) == 1:
        return _reindexed(arrays.array(entries[0], key), source)
    parts = [np.asarray(arrays.host(e, key)).reshape(-1) if e.has(key) else None
             for e in entries]
    kind = next(p.dtype for p in parts if p is not None)
    return _reindexed(tack.array(np.concatenate([p if p is not None else np.zeros(n, kind)
                                                 for p, (_, n) in zip(parts, cells,
                                                                      strict=True)])), source)


def _per_point(geometry, key, kind):
    """The geometry's ``key`` (its points' ghost marks or global ids), one per point:
    the IR's memory where it is a leaf of ``kind``, else its values (computed for a
    descriptor, converted by ``Ghosts`` and ``GlobalIds``), or ``None``."""
    if not geometry.has(key):
        return None
    if not arrays.is_descriptor(geometry, key):
        values = geometry.array(key)
        if values.dtype is kind:
            return values
    return arrays.host(geometry, key)


def to_dataset(tree, dtype, left_out=None):
    """One partition of the tack layout as a Tack ``DataSet``. Whole-dataset fields
    (VTK's field data) are left out, their names added to ``left_out``."""
    from tack.dataset import DataSet
    from tack.dataset.ghosts import Ghosts, hidden_by_points
    from tack.dataset.global_ids import GlobalIds

    geometry = tree["geometry"]
    if geometry.string("space/family", "H1") != "H1":
        raise ValueError(f"the geometry is {geometry.string('space/family')}, not H1")
    order = geometry.value("space/order", 1)
    curved = order not in (None, 1)
    if not curved:
        positions = arrays.array(geometry, "values", dtype)
    else:
        n = geometry.value("num_points")
        if n is None:
            raise ValueError(f"a geometry of order {order} needs num_points (how many of its "
                             "values are points)")
        values = geometry.host("values")
        positions = shared(values[: int(n)], geometry.owner, dtype)
    num_points = tack.arrays.size_of(positions)
    entries = [e for e in tree.children("cells")
               if e.string("shape") is not None or _entry_cells(e) > 0]
    topology, cells, source = _topology(entries, num_points)
    data = DataSet(topology, positions, dtype=dtype or tack.arrays.dtype_of(positions))

    ghosts = _per_cell(entries, cells, "ghosts", source)
    point_ghosts = _per_point(geometry, "ghosts", tack.u8)
    if ghosts is not None or point_ghosts is not None:
        data.ghosts = hidden_by_points(topology, Ghosts(cells=ghosts, points=point_ghosts))
    ids = _per_cell(entries, cells, "global_ids", source)
    point_ids = _per_point(geometry, "global_ids", tack.i64)
    if ids is not None or point_ids is not None:
        data.global_ids = GlobalIds(cells=ids, points=point_ids)
    if curved:
        data.geometry = _field(data, geometry, cells, dtype, "the geometry")
    for field in tree.children("fields"):
        name = field.string("name")
        if field.string("space/family") == "whole_dataset":
            if left_out is not None:
                left_out.append(name)
            continue
        data.fields[name] = _field(data, field, cells, dtype, repr(name), source)
    shapes_ = [None if e.has("structured") or e.string("shape") in ("mixed", *_POLYDATA)
               else _shape(e.string("shape"), f"cells/{i}") for i, e in enumerate(entries)]
    for s in tree.children("sets"):
        data.sets[s.string("name")] = _set(data, s, cells, shapes_)
    return data


def is_octree(item):
    """Whether an IR item's partitions are octree forests (a structured entry of roots
    ``refined`` into octrees)."""
    parts = item.children("partitions")
    if not parts or not parts[0].has("cells"):
        return False
    entries = parts[0].children("cells")
    return len(entries) == 1 and entries[0].has("refined")


def to_octree(item, dtype):
    """An item of octree forests as one Tack ``OctreeDataSet``: the roots from the
    first partition's lattice, every partition's nodes (whole trees) joined, and its
    cell fields one value a node (copied where there are several partitions)."""
    import tack.dataset as td

    parts = item.children("partitions")
    first = parts[0]
    entry = first.children("cells")[0]
    dims = [int(n) for n in np.asarray(entry.host("structured/dims")).reshape(-1)]
    d = 2 if entry.string("shape") == "quad" else 3
    lattice = first["geometry"]["values"]
    if lattice.string("kind") != "uniform":
        raise NotImplementedError("octree roots other than an image are not read")
    origin = lattice.host("origin") if lattice.has("origin") else np.zeros(3)
    spacing = lattice.host("spacing") if lattice.has("spacing") else np.ones(3)
    roots = td.uniform_grid(dims[:d], origin=tuple(np.asarray(origin, float)[:d]),
                            spacing=tuple(np.asarray(spacing, float)[:d]),
                            dtype=dtype or tack.f64)

    def joined(get):
        pieces = [np.asarray(get(p)).reshape(-1) for p in parts]
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def node(p, key):
        return p.children("cells")[0]["refined"].host(key)

    tree, level, key = (joined(lambda p, k=k: node(p, k)) for k in ("tree", "level", "key"))
    mask = (joined(lambda p: p.children("cells")[0].host("hidden"))
            if entry.has("hidden") else None)
    fields, units = {}, {}
    for f, field in enumerate(first.children("fields")):
        name = field.string("name")
        values = [arrays.host(p.children("fields")[f].children("cell_blocks")[0], "values")
                  for p in parts]
        fields[name] = values[0] if len(values) == 1 else np.concatenate(values)
        if field.string("units"):
            units[name] = field.string("units")
    return td.OctreeDataSet(roots, tree, level, key, fields, mask, units=units or None)


def to_amr(item, dtype):
    """An item whose ``hierarchy`` is block-structured AMR as a Tack ``AMRDataSet``:
    each partition's boxes, a box a ``DataSet`` of an image, its fields views of its
    block's arrays between the box's offsets. Copied: a box's values when the boxes
    have ghost layers (``AMRDataSet`` takes none: the interior is kept) or blocked
    components (a box's components one after another, joined into tuples)."""
    from tack.arrays import UniformCoordinates
    from tack.dataset import AMRDataSet, DataSet, StructuredTopology

    hierarchy = item["hierarchy"]
    width = int(hierarchy.value("ratios_num_components", 1) or 1)
    ratios = (np.asarray(hierarchy.host("ratios"), np.int64).reshape(-1, width)
              if hierarchy.has("ratios") else np.zeros((0, width), np.int64))
    every = np.asarray(hierarchy.host("boxes/hi"), np.int64).reshape(-1, 3)
    every_lo = np.asarray(hierarchy.host("boxes/lo"), np.int64).reshape(-1, 3)
    d = 3 if np.any(~((every_lo[:, 2] == 0) & (every[:, 2] == -1))) else 2
    levels, domain = [[] for _ in range(len(ratios) + 1)], None
    for partition in item.children("partitions"):
        lattice = partition["geometry"]["values"]
        if lattice.string("kind") != "uniform":
            raise ValueError("an AMR hierarchy's geometry is level 0's uniform lattice")
        origin = np.asarray(lattice.host("origin") if lattice.has("origin") else np.zeros(3),
                            float)
        spacing = np.asarray(lattice.host("spacing") if lattice.has("spacing") else np.ones(3),
                             float)
        dims = np.asarray(lattice.host("dims"), np.int64)
        domain = ((0,) * d, tuple(int(n) - 1 for n in dims[:d]))
        entry = partition.children("cells")[0]
        lo = np.asarray(entry.host("boxes/lo"), np.int64).reshape(-1, 3)
        hi = np.asarray(entry.host("boxes/hi"), np.int64).reshape(-1, 3)
        level = np.asarray(entry.host("boxes/level"), np.int64).reshape(-1)
        g = int(entry.value("ghost_layers", 0) or 0)
        fields = list(partition.children("fields"))
        for k in range(len(level)):
            lvl = int(level[k])
            refine = np.prod(np.broadcast_to(ratios[:lvl], (lvl, 3)) if lvl else np.ones((1, 3)),
                             axis=0)
            h = spacing / refine
            cells = tuple(int(n) for n in (hi[k] - lo[k] + 1)[:d])
            points = tuple(n + 1 for n in cells)
            topology = StructuredTopology(points, offset=tuple(int(x) for x in lo[k][:d]))
            corner = origin + lo[k] * h
            coords = UniformCoordinates(points, tuple(corner[:d]), tuple(h[:d]))
            data = DataSet(topology, coords, dtype=dtype or tack.f64)
            for field in fields:
                data.fields[field.string("name")] = _amr_field(data, field, k, cells, g, d,
                                                               dtype)
            levels[lvl].append(data)
    return AMRDataSet(levels, [tuple(int(x) for x in r[:d]) if width > 1 else int(r[0])
                               for r in ratios], domain=domain)


def _amr_field(data, field, k, cells, g, d, dtype):
    """Box ``k``'s values of an AMR ``field`` as a Tack ``Field`` on ``data``."""
    import tack.dataset as td

    family = field.string("space/family")
    cell_held = family in ("L2", "cells")
    holder = field.children("cell_blocks")[0] if cell_held else field
    offsets = np.asarray(holder.host("offsets"), np.int64)
    start, end = int(offsets[k]), int(offsets[k + 1])
    values = holder.host("values")
    blocked = holder.string("component_layout") == "blocked"
    if blocked:
        c = int(holder.value("components"))
        box = np.asarray(values).reshape(-1)[start * c:end * c].reshape(c, end - start).T
    else:
        box = np.asarray(values)[start:end]
    copied = blocked
    if g:
        n = [m + (0 if cell_held else 1) for m in cells]
        grown = [m + 2 * g for m in n]
        shaped = box.reshape((*reversed(grown), *box.shape[1:]))
        inner = tuple(slice(g, g + m) for m in reversed(n))
        box = shaped[inner].reshape((-1, *box.shape[1:]))
        copied = True
    box = np.ascontiguousarray(box)
    if copied:
        scalar = scalar_type(box.dtype)
        values = tack.array(box, scalar if box.ndim == 1 else tack.vec(box.shape[1], scalar))
    else:
        values = shared(box, holder.owner, dtype)
    unit = field.string("units")
    if family == "L2":
        return td.Field(td.Constant(data), values, unit)
    if family == "cells":
        return td.Field(td.Values(data, "cells"), values, unit)
    if family == "points":
        return td.Field(td.Values(data, "points"), values, unit)
    return td.Field(td.H1(data), values, unit)


def _set(data, s, cells, shapes_):
    """One IR set as a Tack ``Set`` of ``data``: a point set's ids; a cell or face set's
    cells by index in their entry, made the topology's (copied), a face set's sides
    mapped from CGNS's numbering where ``side_order`` is ``"cgns"``."""
    from tack.dataset.sets import Set

    name, on = s.string("name"), s.string("on")
    if on == "points":
        return Set(data, "points", np.asarray(arrays.host(s, "ids"), np.int64).reshape(-1))
    if on not in ("cells", "faces"):
        raise ValueError(f"set {name!r} is on {on!r}")
    order = s.string("side_order", "vtk")
    members, sides = [], []
    for b, (first, count), shape in zip(s.children("cell_blocks"), cells, shapes_, strict=True):
        if not b.has("cells"):
            continue
        local = np.asarray(arrays.host(b, "cells"), np.int64).reshape(-1)
        if local.size and (local.min() < 0 or local.max() >= count):
            raise ValueError(f"set {name!r} names cells outside its entry's {count}")
        members.append(first + local)
        if on == "faces":
            side = np.asarray(arrays.host(b, "sides"), np.int64).reshape(-1)
            if order == "cgns":
                if shape is None or shape.__name__ not in _CGNS_SIDES:
                    raise NotImplementedError(f"set {name!r}: CGNS's sides of these cells")
                table = np.asarray(_CGNS_SIDES[shape.__name__], np.int64)
                if side.size and (side.min() < 0 or side.max() >= table.size):
                    raise ValueError(f"set {name!r} names a side a {shape.__name__} cell does "
                                     f"not have (CGNS numbers {table.size} faces)")
                side = table[side]
            elif order != "vtk":
                raise NotImplementedError(f"set {name!r}: sides in {order!r} order")
            sides.append(side)
    ids = np.concatenate(members) if members else np.zeros(0, np.int64)
    if on == "cells":
        return Set(data, "cells", ids)
    return Set.from_sides(data, ids, np.concatenate(sides) if sides else np.zeros(0, np.int64))


def _field(data, field, cells, dtype, what, source=None):
    """One IR field (or the geometry) as a Tack ``Field`` of ``data``; cell values picked
    by ``source`` for polydata's cells."""
    import tack.dataset as td
    from tack.dataset._cell_blocks import cell_block_values

    family = field.string("space/family")
    order = field.value("space/order")
    basis = field.string("space/basis")
    unit = field.string("units")
    if field.string("space/node_order", "tack") != "tack":
        raise NotImplementedError(f"{what}: dof-table rows in "
                                  f"{field.string('space/node_order')!r} node order")
    blocks = field.children("cell_blocks")
    if blocks and len(blocks) > len(cells) and not any(n for _, n in cells):
        blocks = []                                 # a partition without cells
    if blocks and len(blocks) != len(cells):
        raise ValueError(f"{what}: {len(blocks)} entries of values for {len(cells)} entries "
                         "of cells")
    options = {} if basis is None or basis == "nodal" else {"basis": basis}

    def per_block(key):
        """The entries' ``key`` as one array over the cells, each entry's shared."""
        parts, where = [], []
        for b, (first, n) in zip(blocks, cells, strict=True):
            if b.has(key):
                parts.append(arrays.array(b, key, dtype))
                where.append((first, n))
            elif n:
                raise ValueError(f"{what}: an entry of {n} cells without its {key}")
        if not parts:
            return tack.empty((0,), dtype or tack.f64, device="cpu")
        return _reindexed(cell_block_values(parts, where) if len(parts) > 1 else parts[0],
                          source)

    def orders():
        return np.concatenate([np.asarray(arrays.host(b, "orders")).reshape(-1)
                               for b in blocks]).astype(np.int32) if blocks else np.zeros(
                                   0, np.int32)

    if family == "points":
        return td.Field(td.Values(data, "points"), arrays.array(field, "values", dtype), unit)
    if family == "cells":
        return td.Field(td.Values(data, "cells"), per_block("values"), unit)
    if family == "H1":
        values = arrays.array(field, "values", dtype)
        if order in (None, 1):
            return td.Field(td.H1(data, **options), values, unit)
        if order == "per_cell":
            raise NotImplementedError(f"{what}: H1 with an order per cell")
        tables = [_ids(b, "dof_table") for b in blocks if b.has("dof_table")]
        if len(tables) != len([n for _, n in cells if n]):
            raise ValueError(f"{what}: H1 of order {order} needs a dof table on every entry "
                             "with cells")
        widths = {tack.arrays.size_of(t) // n for t, (_, n) in zip(tables, cells) if n}
        if len(widths) > 1:
            # Shapes of different node counts: Tack keeps one table of one width, so the
            # nodes go into its own space, numbered by entity (copied).
            return _by_entity(data, field, blocks, cells, int(order), options, unit, dtype)
        table = tables[0] if len(tables) == 1 else tack.array(np.concatenate(   # copied
            [tack.arrays.to_host(t).reshape(-1) for t in tables]))
        return td.Field(td.H1(data, order=int(order), dofs=table, **options), values, unit)
    if family == "L2":
        if basis == "nodal":
            return _nodal(data, field, blocks, order, orders, unit, what)
        if order == "per_cell":
            space = td.L2(data, order=tack.array(orders()), **options)
        elif order in (None, 0):
            return td.Field(td.Constant(data), per_block("values"), unit)
        else:
            space = td.L2(data, order=int(order), layout="blocks", **options)
        values = per_block("values")
        if tack.arrays.size_of(values) != space.size:
            raise ValueError(f"{what}: {space!r} holds {space.size} values, the entries "
                             f"{tack.arrays.size_of(values)}")
        return td.Field(space, values, unit)
    raise NotImplementedError(f"{what}: a field of space family {family!r}")


def _by_entity(data, field, blocks, cells, order, options, unit, dtype):
    """An ``H1`` field given as values and a dof table per block, of different widths
    (hexahedra's 27 nodes beside tetrahedra's 10), as a field of Tack's own ``H1``
    space of ``order``, numbered by entity: each cell's nodes, in its row's order
    (Tack's lexicographic or lattice order), written where the space keeps them.
    Copied. A node two cells share is written by both, with the same value from a
    consistent producer."""
    import tack.dataset as td
    from tack.dataset.carry import _node_entries

    host = np.asarray(field.host("values"))
    space = td.H1(data, order=order, **options)
    index, entry, _, total = _node_entries(space, tack.array(np.zeros(space.size)))
    index = np.asarray(tack.arrays.to_host(index))[:total]
    entry = np.asarray(tack.arrays.to_host(entry))
    # One more slot than the space: where it keeps no value (a pyramid's face shared
    # with a tetrahedron), index points past its end.
    out = np.zeros((space.size + 1, *host.shape[1:]), host.dtype)
    for b, (first, n) in zip(blocks, cells, strict=True):
        if not n:
            continue
        table = np.asarray(arrays.host(b, "dof_table")).reshape(n, -1).astype(np.int64)
        at = entry[first:first + n, None] + np.arange(table.shape[1])[None, :]
        out[index[at].reshape(-1)] = host[table.reshape(-1)]
    out = out[: space.size]
    if dtype is not None and out.dtype.kind == "f":
        out = out.astype(dtype.numpy_dtype)
    element = scalar_type(out.dtype) if out.ndim == 1 else tack.vec(out.shape[1],
                                                                     scalar_type(out.dtype))
    return td.Field(space, tack.array(out, dtype=element), unit)


def _nodal(data, field, blocks, order, orders, unit, what):
    """An ``L2`` field given at the producer's own nodes (``space/basis: "nodal"``, the
    nodes at ``space/nodes/<shape>/<order>``, parametric coordinates on Tack's reference
    cells), read into Tack's ``L2`` of the same polynomials by
    ``tack.dataset.nodal.from_nodal``, exactly. Hexahedra at Gauss-Legendre points in
    Tack's order keep the producer's array; anything else is converted."""
    from tack.dataset.nodal import from_nodal

    nodes = {}
    for name in field.names("space/nodes"):
        shape = _shape(name, what)
        for key in field.names(f"space/nodes/{name}"):
            if not key.isdigit():                         # "<order>_num_components"
                continue
            at = arrays.host(field[f"space/nodes/{name}"], key)
            nodes.setdefault(name, {})[int(key)] = (
                np.asarray(at, np.float64).reshape(-1, shape.DIMENSION))
    if not nodes:
        raise ValueError(f"{what}: a nodal basis without nodes (space/nodes/<shape>/<order>)")
    if order == "per_cell":
        order = orders()
    elif order is None:
        raise ValueError(f"{what}: a nodal basis needs an order")
    else:
        order = int(order)
    parts = [b for b in blocks if b.has("values")]
    if len(parts) == 1:
        values = arrays.array(parts[0], "values")   # kept as it is where nothing converts
    else:
        values = np.concatenate([np.asarray(arrays.host(b, "values")) for b in parts]) \
            if parts else np.zeros(0)
    return from_nodal(data, values, order=order, nodes=nodes, unit=unit)
