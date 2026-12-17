# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Fides data as Tack datasets, through Fides' Python bindings: no VTK.

Fides reads simulation data (ADIOS2 files and streams, in-memory Conduit nodes)
through a JSON data model, into an intermediate representation (the IR): a
Conduit tree of items, partitions, coordinates, cells and fields whose arrays
are the data's own buffers (Fides' ``docs/dev/ir.md``). ``Reader`` reads a data
model step by step, and ``to_dataset`` converts an IR read otherwise; both give
what ``tack.interop.vtk.vtk_to_dataset`` gives for the same data in VTK.

Every array is the IR's own memory, read-only, kept alive by the Tack array that
holds it, on the CPU. Fides' implicit forms stay implicit: uniform points are
``UniformCoordinates``, rectilinear ones a ``CartesianProduct``, points kept as
three arrays ``Components`` of them, cells of one shape implicit types and
offsets, and constant cell types a ``ConstantArray``. What is copied: explicit
cells' offsets (Fides keeps a count per cell), the cells of polydata with
several kinds of cells (gathered in VTK's order), and floating-point values
converted to another ``dtype``.

Fides' finite-element data model gives partitions in Tack's own terms: cells in
blocks of one shape (an ``UnstructuredTopology`` whose shape groups are the
blocks, each block's rows the IR's), fields in spaces (``H1``, ``L2`` of one
order or an order per cell, ``Constant``, values on points or cells) with their
units, a curved geometry, ghost marks, global ids and sets. A field's per-block
values are one array without a copy. Its array descriptors become Tack's
implicit arrays (``ConstantArray``, ``CountingArray``, ``View``,
``Permutation``, ``Concatenate``, ...); a view of a stored array is a slice of
its memory, and what Tack has no implicit array for is computed by Fides.

The design is ``docs/design/plans/fides-reader.md``."""

import os

import tack

__all__ = ["Reader", "read", "to_dataset"]


def _fides():
    try:
        import fides
    except ImportError as error:
        raise ImportError("tack.interop.fides needs Fides' Python bindings (the 'fides' "
                          "module, built from Fides' python/ directory)") from error
    return fides


def to_dataset(ir, dtype=None):
    """Converts Fides' IR into Tack datasets, sharing its memory.

    Parameters
    ----------
    ir : fides.Data or fides.IR or conduit.Node
        The IR: what ``fides.Reader.read`` gives, one built with ``fides.IR``,
        or a ``conduit.Node`` in its layout (which the result then keeps alive).
    dtype : tack.ScalarType, optional
        Type of the points and floating-point fields, converted (copied) where
        it differs; by default each array keeps its own type.

    Returns
    -------
    PartitionedDataSet or AMRDataSet or OctreeDataSet or dict
        A ``PartitionedDataSet`` of the partitions of an IR of one unnamed item
        (an ``AMRDataSet`` of its boxes when the item has an AMR ``hierarchy``,
        an ``OctreeDataSet`` when its roots are refined into octrees);
        otherwise a ``dict`` of them by item name (``"item<i>"`` for an item
        without one).

    Raises
    ------
    NotImplementedError
        For data this module does not read: Fides' custom types (``fides/xgc``
        and the other fusion types), cell grids, fields that keep their
        components apart, cell types Tack does not have; in finite-element
        partitions, a nodal basis given by its nodes, CGNS node or side order,
        and ``H1`` dof tables of different node counts.
    ValueError
        For an IR that is not consistent (cells past their connectivity, grid
        dimensions that differ between points and cells).

    Notes
    -----
    Whole-dataset fields (VTK's field data) are left out with a warning naming
    them, until Tack's datasets have a place for them (issue #677).
    """
    converted, left_out = _convert(ir, dtype)
    from ._regular import warn_left_out

    warn_left_out(left_out)
    return converted


def _convert(ir, dtype):
    from tack.dataset import PartitionedDataSet

    from ._tree import Tree

    node = getattr(ir, "node", ir)
    root = Tree(node, ir)
    left_out, out, named = [], {}, False
    with tack.device("cpu"):
        for i, item in enumerate(root.children("items")):
            name = item.string("name")
            named = named or name is not None
            key = name if name is not None else f"item{i}"
            if key in out:
                key = f"{key}#{i}"
            from . import _tack_layout

            if item.has("hierarchy"):
                out[key] = _tack_layout.to_amr(item, dtype)       # an AMRDataSet
                continue
            if _tack_layout.is_octree(item):
                out[key] = _tack_layout.to_octree(item, dtype)    # an OctreeDataSet
                continue
            pieces = []
            for partition in item.children("partitions"):
                piece, dropped = _partition(partition, dtype)
                pieces.append(piece)
                left_out += dropped
            out[key] = PartitionedDataSet(pieces)
    if len(out) == 1 and not named:
        return next(iter(out.values())), left_out
    return out, left_out


def _partition(tree, dtype):
    from . import _finite_element, _regular, _tack_layout

    if _tack_layout.is_tack_layout(tree):
        left_out = []
        return _tack_layout.to_dataset(tree, dtype, left_out), left_out
    if tree.has("cell_grid"):
        raise NotImplementedError(
            "cell-grid partitions (vtkCellGrid's) are not read: read them with VTK's "
            "vtkFidesReader and tack.interop.vtk.vtk_to_dataset")
    if tree.string("cell_set/type") == "cell_blocks":
        return _finite_element.to_dataset(tree, dtype), []
    return _regular.to_dataset(tree, dtype)


def _input_type(fides, data_model):
    """Fides' input type of a data model: a BP file's own attributes, a JSON file, or a
    JSON string."""
    text = os.fspath(data_model)
    if text.lstrip().startswith("{"):
        return fides.InputType.JSONString
    if text.rstrip("/").endswith(".bp") or os.path.isdir(text):
        return fides.InputType.BPFile
    return fides.InputType.JSONFile


def _assembly(node):
    """A ``conduit.Node`` assembly tree as nested ``dict``s: ``name``, ``children``,
    ``datasets``."""
    if node is None or node.number_of_children() == 0:
        return None

    def walk(n):
        out = {"name": n["name"] if n.has_path("name") else None, "children": [],
               "datasets": []}
        if n.has_path("children"):
            c = n.fetch_existing("children")
            out["children"] = [walk(c.child(i)) for i in range(c.number_of_children())]
        if n.has_path("datasets"):
            d = n.fetch_existing("datasets")
            out["datasets"] = [d.child(i).value() for i in range(d.number_of_children())]
        return out

    return walk(node)


class Reader:
    """Reads a Fides data model into Tack datasets, step by step.

    Parameters
    ----------
    data_model : str or os.PathLike
        The data model: a JSON file, a JSON string, or a BP file that keeps its
        own data model in its attributes (as Fides' writer makes them).
    sources : mapping, optional
        The data model's data sources by name: a path (file or stream) or a
        ``conduit.Node`` to read from. A BP file given as ``data_model`` is its
        own source, ``"source"``, unless this says otherwise.
    params : mapping, optional
        ADIOS2 engine parameters by data source: ``{source: {name: value}}``.
    world : tack.communication.World or mpi4py communicator, optional
        The ranks reading together: Fides reads collectively over its
        communicator, and by default each rank reads its share of the blocks.
    streaming : bool, optional
        Whether to read the sources as streams, a step at a time in order
        (default false: any step, in any order).

    Raises
    ------
    ImportError
        If Fides' Python bindings are not installed.
    """

    def __init__(self, data_model, sources=None, params=None, world=None, streaming=False):
        fides = _fides()
        input_type = _input_type(fides, data_model)
        self._world = world
        comm = None if world is None else getattr(world, "_comm", world)
        self._reader = fides.Reader(os.fspath(data_model), input_type, bool(streaming), params,
                                    False, comm)
        self._streaming = bool(streaming)
        self._metadata = None
        self._step_time = None
        sources = dict(sources or {})
        if input_type == fides.InputType.BPFile and not sources:
            sources["source"] = os.fspath(data_model)
        for name, source in sources.items():
            if hasattr(source, "number_of_children"):
                self._reader.set_data_source_node(name, source)
            else:
                self._reader.set_data_source_path(name, os.fspath(source))

    @property
    def metadata(self):
        """Gives Fides' metadata of the data: ``number_of_blocks``, ``number_of_steps``,
        ``fields``, ``time_array``, ... (a ``dict``)."""
        if self._metadata is None:
            self._metadata = dict(self._reader.read_metadata())
        return self._metadata

    @property
    def number_of_steps(self):
        """Gives the number of steps (1 where the data has no steps)."""
        return int(self.metadata.get("number_of_steps", 1))

    @property
    def number_of_blocks(self):
        """Gives the number of blocks (Fides' partitions) of a step."""
        return int(self.metadata.get("number_of_blocks", 0))

    @property
    def times(self):
        """Gives the time of each step, or ``None`` where the data has none or is a
        stream (whose steps are known one at a time: ``time``)."""
        if self._streaming:
            return None
        times = self.metadata.get("time_array")
        return None if times is None else [float(t) for t in times]

    @property
    def time(self):
        """Gives a stream's current step's time, or ``None`` where it has none."""
        if not self._streaming:
            raise ValueError("time is a stream's current step's: times gives a file's")
        return self._step_time

    @property
    def fields(self):
        """Gives the fields as ``(name, association)`` pairs."""
        return [(f["name"], f["association"]) for f in self.metadata.get("fields", [])]

    @property
    def dataset_names(self):
        """Gives the names of the data model's datasets (``datasets[]``), or none."""
        return list(self._reader.dataset_names())

    @property
    def assembly(self):
        """Gives the data model's assembly over its datasets as nested ``dict``s
        (``name``, ``children``, ``datasets``), or ``None``."""
        return _assembly(self._reader.schema_assembly)

    def _blocks(self):
        """This rank's share of the blocks: contiguous, the first ranks one more."""
        world = self._world
        size = getattr(world, "size", None)
        if size is None and world is not None:
            size, rank = world.Get_size(), world.Get_rank()
        else:
            rank = getattr(world, "rank", 0)
        if not size or size == 1:
            return None
        n = self.number_of_blocks
        share, extra = divmod(n, size)
        first = rank * share + min(rank, extra)
        return list(range(first, first + share + (rank < extra)))

    def read(self, step=None, fields=None, blocks=None, datasets=None, dtype=None):
        """Reads a step.

        Parameters
        ----------
        step : int, optional
            The step; by default the first, or with ``streaming`` the step
            ``advance`` reached (a step may not be named then).
        fields : list, optional
            The fields to read: names, or ``(name, association)`` pairs; by
            default all of them.
        blocks : list of int, optional
            The blocks to read; by default all of them, or with a ``world`` of
            several ranks this rank's share.
        datasets : list of str, optional
            The datasets of a ``datasets[]`` data model to read; by default all.
        dtype : tack.ScalarType, optional
            Type of the points and floating-point fields, converted where it
            differs; by default each keeps its own.

        Returns
        -------
        PartitionedDataSet or dict
            As ``to_dataset`` gives it, each dataset's ``time`` the step's.

        Raises
        ------
        ValueError
            If a step is named when streaming.
        NotImplementedError
            For data this module does not read (see ``to_dataset``).
        """
        selections = {}
        if step is not None:
            if self._streaming:
                raise ValueError("a stream is read a step at a time: advance() to the next")
            selections["step_selection"] = int(step)
        if fields is not None:
            selections["fields"] = list(fields)
        blocks = self._blocks() if blocks is None else list(blocks)
        if blocks is not None:
            selections["block_selection"] = blocks
        if datasets is not None:
            selections["dataset_selection"] = list(datasets)
        data = self._reader.read(selections)
        out = to_dataset(data, dtype)
        time = self._time(step)
        if time is not None:
            for pieces in (out.values() if isinstance(out, dict) else [out]):
                for piece in pieces:
                    piece.time = time
        return out

    def _time(self, step):
        if self._streaming:
            return self.time
        times = self.times
        return None if not times else times[0 if step is None else int(step)]

    def advance(self, wait=True):
        """Moves a stream to its next step.

        Parameters
        ----------
        wait : bool, optional
            Whether to wait for a step the writer has not finished (default
            true); without, such a step gives ``None``, and ``advance`` may be
            called again.

        Returns
        -------
        bool or None
            Whether there is a next step (false at the end of the stream);
            ``None`` where it is not ready and ``wait`` is false.

        Raises
        ------
        ValueError
            If the reader does not stream.
        """
        import time

        if not self._streaming:
            raise ValueError("advance() moves a stream: read(step) reads any step of a file")
        fides = _fides()
        while True:
            status = self._reader.prepare_next_step()
            self._metadata = None                       # the step's own
            if status == fides.StepStatus.OK:
                # Read now: Fides ends the step when its data are read.
                value = self.metadata.get("time_value")
                self._step_time = None if value is None else float(value)
                return True
            if status == fides.StepStatus.EndOfStream:
                return False
            if not wait:
                return None
            time.sleep(0.01)                            # NotReady: the writer is behind

    def __iter__(self):
        """Gives each step in turn: every step of a file, or a stream's until it ends."""
        if self._streaming:
            while self.advance():
                yield self.read()
        else:
            for step in range(self.number_of_steps):
                yield self.read(step)

    def close(self):
        """Closes the data sources."""
        self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read(data_model, sources=None, step=None, **options):
    """Reads one step of a Fides data model into Tack datasets.

    Parameters
    ----------
    data_model : str or os.PathLike
        The data model, as ``Reader`` takes it.
    sources : mapping, optional
        The data sources by name, as ``Reader`` takes them.
    step : int, optional
        The step (by default the first).
    **options : object
        ``params`` and ``world`` for ``Reader``; ``fields``, ``blocks``,
        ``datasets`` and ``dtype`` for ``Reader.read``.

    Returns
    -------
    PartitionedDataSet or dict
        As ``Reader.read`` gives it.

    Raises
    ------
    ImportError
        If Fides' Python bindings are not installed.
    NotImplementedError
        For data this module does not read (see ``to_dataset``).
    """
    opening = {k: options.pop(k) for k in ("params", "world") if k in options}
    with Reader(data_model, sources, **opening) as reader:
        return reader.read(step, **options)
