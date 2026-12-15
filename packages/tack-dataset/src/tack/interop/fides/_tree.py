# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Walking Fides' IR, and its arrays as Tack arrays over the IR's own memory."""

import numpy as np

import tack


class Tree:
    """A node of the IR, read as Tack needs it: values, strings, children, and leaves
    as NumPy arrays over the IR's memory.

    ``owner`` is what the IR came as: a ``fides.Data`` or ``fides.IR``, whose
    ``array(path)`` gives an array that keeps its own buffer alive (and nothing
    else of the read), or a ``conduit.Node``, whose leaves are views that the node
    keeps alive. ``path`` is this node's path from the IR's root."""

    __slots__ = ("node", "owner", "path")

    def __init__(self, node, owner, path=""):
        self.node, self.owner, self.path = node, owner, path

    def full(self, key):
        """The path of ``key`` from the IR's root."""
        return f"{self.path}/{key}" if self.path else key

    def has(self, key):
        return self.node.has_path(key)

    def __getitem__(self, key):
        return Tree(self.node.fetch_existing(key), self.owner, self.full(key))

    def value(self, key, default=None):
        """The leaf at ``key`` as a Python value: a string, a number (a leaf of one
        value), or a NumPy array; ``default`` where there is none."""
        if not self.has(key):
            return default
        v = self.node.fetch_existing(key).value()
        if isinstance(v, np.ndarray):
            return v.reshape(-1)[0].item() if v.size == 1 else v
        if isinstance(v, np.generic):
            return v.item()
        return v

    def string(self, key, default=None):
        v = self.value(key, default)
        return v if v is None or isinstance(v, str) else str(v)

    def children(self, key):
        """The children of the list (or object) at ``key``, in order; none where
        there is no such node."""
        if not self.has(key):
            return []
        node = self.node.fetch_existing(key)
        full = self.full(key)
        return [Tree(node.child(i), self.owner, f"{full}/{i}")
                for i in range(node.number_of_children())]

    def names(self, key):
        """The names of the children of the object at ``key``."""
        if not self.has(key):
            return []
        return list(self.node.fetch_existing(key).child_names())

    def width(self, key):
        """The components of each tuple of the leaf at ``key`` (``key_num_components``,
        1 where absent)."""
        return int(self.value(key + "_num_components", 1) or 1)

    def host(self, key):
        """The leaf at ``key`` as a contiguous NumPy array over the IR's memory, of
        shape ``(n,)`` or ``(n, components)``."""
        if hasattr(self.owner, "array"):
            values = np.asarray(self.owner.array(self.full(key)))
        else:
            values = np.atleast_1d(np.asarray(self.node.fetch_existing(key).value()))
        width = self.width(key)
        values = values.reshape(-1, width) if width > 1 else values.reshape(-1)
        return np.ascontiguousarray(values)

    def array(self, key, dtype=None, element=None):
        """The leaf at ``key`` as a Tack array on the CPU (``shared``)."""
        return shared(self.host(key), self.owner, dtype=dtype, element=element)


def scalar_type(dtype):
    """Tack's scalar type of a NumPy dtype."""
    from tack.lang.types import from_numpy_dtype

    return from_numpy_dtype(np.dtype(dtype))


def shared(values, owner, dtype=None, element=None):
    """``values`` (a NumPy array, ``(n,)`` or ``(n, components)``) as a read-only Tack
    array on the CPU over the same memory, holding ``owner`` (what keeps the memory
    alive) for as long as it lives. ``dtype`` converts floating-point values to that
    type, which copies; ``element`` gives the element type outright (a vector type for
    rows of components, a scalar type for a flat array)."""
    if element is None:
        scalar = scalar_type(values.dtype)
        if dtype is not None and values.dtype.kind == "f" and scalar != dtype:
            values, scalar = values.astype(dtype.numpy_dtype), dtype
            owner = None                                # a copy: its own memory
        element = scalar if values.ndim == 1 else tack.vec(values.shape[1], scalar)
    n = values.shape[0]
    if n == 0:
        return tack.empty((0,), element, device="cpu")
    values = np.ascontiguousarray(values)
    out = tack.array_from_ptr(values, (n,), element, device="cpu")
    out._fides_owner = (values, owner)                  # the memory lives as long as the array
    return out
