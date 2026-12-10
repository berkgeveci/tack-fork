"""Box set from per-box arrays: joined copy (current) against a table of addresses
(prototype, TACK_BOX_SET_TABLES=1). Helpers to give a hierarchy's boxes separate
arrays, or FAB-like arrays grown by ghost layers."""
import numpy as np

import tack
from tack.dataset.amr import AMRDataSet
from tack.dataset.box_set import _FabCells
from tack.dataset.dataset import DataSet, Field
from tack.dataset.sets import Sets
from tack.dataset.spaces import Constant
from tack.dataset.partitioned import PartitionedDataSet


def _array_of(host, width, dtype):
    if width:
        return tack.array(host.reshape(-1, width), tack.vec(width, dtype))
    return tack.array(host.ravel(), dtype)


def rebuilt(amr, names, layout, g=1, junk=1e30):
    """``amr`` with the cell fields ``names`` in each box held as ``layout``:
    ``"separate"`` (each box its own array, a copy), ``"fab"`` (each box its own
    array grown by ``g`` ghost layers, junk in the ghosts, read through
    ``_FabCells``)."""
    from tack import arrays

    levels = [[] for _ in range(amr.num_levels)]
    for level, box in amr:
        fields = []
        for n, f in box.fields.items():
            if n not in names:
                fields.append((n, f))
                continue
            width = arrays.width_of(f.values)
            dtype = arrays.dtype_of(f.values)
            host = np.ascontiguousarray(f.values.numpy())
            if layout == "separate":
                values = _array_of(host.copy(), width, dtype)
            else:
                nx, ny, nz = (int(d) - 1 for d in box.topology.point_dims)
                w = width or 1
                grown = np.full((nz + 2 * g, ny + 2 * g, nx + 2 * g, w), junk,
                                host.dtype)
                grown[g:g + nz, g:g + ny, g:g + nx] = host.reshape(nz, ny, nx, w)
                values = _FabCells(_array_of(grown, width, dtype), nx, ny, nz, g)
            fields.append((n, Field._assembled(Constant(box), values, f.unit)))
        made = DataSet._assembled(box.topology, box.geometry, fields, box.ghosts,
                                  box.global_ids, box.origin, box.time, box.time_unit)
        made._sets = Sets(box.topology, box._sets)
        levels[level].append(made)
    out = AMRDataSet.__new__(AMRDataSet)
    out.__dict__.update({k: v for k, v in amr.__dict__.items()
                         if not k.startswith(("_box_set_joined", "_advection", "_probe"))})
    out.levels = tuple(PartitionedDataSet(p, amr.world) for p in levels)
    return out
