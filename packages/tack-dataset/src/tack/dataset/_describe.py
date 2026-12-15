# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What ``print`` shows of a dataset, a topology or pieces: VTK's ``PrintSelf`` style,
``Key: value`` lines indented two spaces a level, parts nested under their names.

``str`` is the description, ``repr`` stays one line (as VTK's Python objects do). A
description reads what the objects know already, apart from an unstructured
topology's count of cells by type, which takes one histogram of the types where the
cells have not been grouped yet. Nothing is copied to the host.
"""

from tack import arrays

#: Pieces of a partitioned dataset described one by one; the rest are counted.
MAX_PIECES = 8

_STEP = "  "


def describe(obj):
    """``obj``'s class name, then what ``body`` says of it, one level in."""
    return "\n".join([type(obj).__name__, *body(obj, _STEP)])


def body(obj, indent=""):
    """The lines describing ``obj`` (a ``DataSet``, ``PartitionedDataSet`` or
    topology), each starting with ``indent``."""
    from tack.dataset.dataset import DataSet
    from tack.dataset.partitioned import PartitionedDataSet

    if isinstance(obj, DataSet):
        return _dataset(obj, indent)
    if isinstance(obj, PartitionedDataSet):
        return _pieces(obj, indent)
    return _topology(obj, indent)


def type_name(values):
    """``f64``, ``vec(3, f64)``: the element type of ``values``, without ``tack.``."""
    return str(arrays.element_type(values)).replace("tack.", "")


def field_text(field):
    """One line for a field: its space, how many values of what, how they are kept."""
    values = field.values
    kept = (f"implicit ({values!r})" if isinstance(values, arrays._Implicit)
            else "stored")
    parts = [repr(field.space), f"{arrays.size_of(values)} x {type_name(values)}", kept]
    if field.unit is not None:
        parts.append(f"in {field.unit}")
    if field.gradient is not None:
        parts.append("with its gradient")
    return ", ".join(parts)


def _dataset(data, indent):
    inner = indent + _STEP
    lines = [f"{indent}Cells: {data.num_cells}",
             f"{indent}Points: {data.num_points}",
             f"{indent}Device: {data.device}",
             f"{indent}Topology: {type(data.topology).__name__}",
             *_topology(data.topology, inner, counts=False),
             f"{indent}Geometry: {field_text(data.geometry)}"]
    if any(data.origin):
        lines.append(f"{indent}Origin: ({', '.join(f'{x:g}' for x in data.origin)})")
    if data.time is not None:
        unit = "" if data.time_unit is None else f" {data.time_unit}"
        lines.append(f"{indent}Time: {data.time:g}{unit}")
    fields = data.fields.entries()
    lines.append(f"{indent}Fields: {len(fields) or 'none'}")
    lines += [f"{inner}{name}: {field_text(field)}" for name, field in fields]
    if data.sets:
        lines.append(f"{indent}Sets: {len(data.sets)}")
        lines += [f"{inner}{name}: {len(s)} {s.on}" for name, s in data.sets.items()]
    lines.append(f"{indent}Ghosts: {_marked(data.ghosts, 'marked')}")
    if data._ghosts_lost:
        from tack.dataset.ghosts import _lost

        lost = _lost(data._ghosts_lost)
        for what, kind in (("cells", "Cell"), ("points", "Point")):
            reason = getattr(lost, what)
            if reason:
                said = "no reason given" if reason is True else reason
                lines.append(f"{inner}Lost {kind} Marks: {said}")
    lines.append(f"{indent}Global Ids: {_marked(data.global_ids, 'numbered')}")
    return lines


def _marked(part, word):
    """``cells and points marked``, ``cells marked``, ``none``."""
    if part is None:
        return "none"
    held = [what for what in ("cells", "points") if getattr(part, what) is not None]
    return f"{' and '.join(held)} {word}" if held else "none"


def _pieces(pds, indent):
    pieces = list(pds)
    inner = indent + _STEP
    lines = [f"{indent}Partitions: {len(pieces)}",
             f"{indent}Cells: {sum(p.num_cells for p in pieces)}",
             f"{indent}Points: {sum(p.num_points for p in pieces)}"]
    world = pds.world
    if world.size > 1:
        lines.append(f"{indent}World: rank {world.rank} of {world.size}")
    for i, piece in enumerate(pieces[:MAX_PIECES]):
        lines.append(f"{indent}Partition {i}: {type(piece).__name__}")
        lines += _dataset(piece, inner)
    if len(pieces) > MAX_PIECES:
        lines.append(f"{indent}... {len(pieces) - MAX_PIECES} more partitions")
    return lines


def _topology(topology, indent, counts=True):
    """A topology's lines; ``counts`` adds its cells and points (a dataset says them
    itself)."""
    from tack.dataset.topology import StructuredTopology, UnstructuredTopology

    lines = []
    if counts:
        lines += [f"{indent}Cells: {topology.num_cells}",
                  f"{indent}Points: {topology.num_points}"]
    if isinstance(topology, StructuredTopology):
        lines.append(f"{indent}Point Dimensions: {topology.point_dims}")
        if any(topology.offset):
            lines.append(f"{indent}Offset: {topology.offset}")
    shapes = _shapes(topology)
    if shapes:
        lines.append(f"{indent}Cell Types: "
                     + ", ".join(f"{count} {name}" for name, count in shapes))
    if isinstance(topology, UnstructuredTopology) and topology.has_polyhedra:
        lines.append(f"{indent}Polyhedra: with their faces")
    lines.append(f"{indent}Id Type: {str(topology.id_dtype).replace('tack.', '')}")
    return lines


def _shapes(topology):
    """``[(shape name, count)]`` for its cells: a structured topology's one shape, an
    unstructured one's by type (from its groups when it has made them, else from one
    histogram), a polyhedral, polygonal or polyline topology's one kind."""
    from tack.dataset import shapes
    from tack.dataset.topology import StructuredTopology, UnstructuredTopology, _type_counts

    n = topology.num_cells
    if not n:
        return []
    if isinstance(topology, StructuredTopology):
        return [(topology.groups()[0].shape.__name__, n)]
    if not isinstance(topology, UnstructuredTopology):
        return [(type(topology).__name__.replace("Topology", ""), n)]
    if topology._groups is not None:
        found = {}
        for group in topology._groups:
            name = group.shape.__name__
            found[name] = found.get(name, 0) + group.count
        return list(found.items())
    if isinstance(topology.types, arrays.ConstantArray):
        return [(_shape_name(shapes, int(topology.types.value.numpy().reshape(-1)[0])), n)]
    with topology.device:
        _, per_type = _type_counts(topology.types, n)
    per_type = per_type.numpy()
    return [(_shape_name(shapes, t), int(per_type[t])) for t in per_type.nonzero()[0]]


def _shape_name(shapes, type_id):
    if type_id == int(shapes.POLYGON):
        return "Polygon"
    if type_id == int(shapes.POLYHEDRON):
        return "Polyhedron"
    shape = shapes._BY_ID.get(type_id)
    return shape.__name__ if shape is not None else f"type {type_id}"
