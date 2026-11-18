# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Structural children of Tack IR, independent of pass annotations.

Add new node kinds here when extending the IR. Unknown nodes fail loudly;
metadata such as dtype, shape dependencies, and source information is not
part of the tree. The traversal visits each occurrence of a shared node.
"""

import copy

from tack.lang import ir
from tack.lang.types import ScalarType

# (attribute, role). Lists have plural roles; only optional_expr may be None.
CHILD_FIELDS = {
    ir.IRModule: (('functions', 'functions'),),
    ir.IRFunction: (('params', 'params'), ('body', 'stmts')),
    ir.IRParam: (),
    ir.IRParallelFor: (('start', 'expr'), ('end', 'expr'), ('body', 'stmts')),
    ir.IRSequentialFor: (('start', 'expr'), ('end', 'expr'),
                         ('step', 'optional_expr'), ('body', 'stmts')),
    ir.IRWhile: (('condition', 'expr'), ('body', 'stmts')),
    ir.IRBreak: (),
    ir.IRContinue: (),
    ir.IRIf: (('condition', 'expr'), ('then_body', 'stmts'), ('else_body', 'stmts')),
    ir.IRIfExp: (('condition', 'expr'), ('then_value', 'expr'), ('else_value', 'expr')),
    ir.IRBinOp: (('left', 'expr'), ('right', 'expr')),
    ir.IRUnaryOp: (('operand', 'expr'),),
    ir.IRCompare: (('left', 'expr'), ('right', 'expr')),
    ir.IRBoolOp: (('values', 'exprs'),),
    ir.IRArrayLoad: (('array', 'expr'), ('index', 'expr')),
    ir.IRArrayStore: (('array', 'expr'), ('index', 'expr'), ('value', 'expr')),
    ir.IRAtomicOp: (('array', 'expr'), ('index', 'expr'), ('value', 'expr')),
    ir.IRConstant: (),
    ir.IRName: (),
    ir.IRAttribute: (('obj', 'expr'),),
    ir.IRCall: (('args', 'exprs'),),
    ir.IRAssign: (('value', 'expr'),),
    ir.IRReturn: (('value', 'optional_expr'),),
    ir.IRCast: (('value', 'expr'),),
    ir.IRSharedAlloc: (('size', 'expr'),),
    ir.IRLocalAlloc: (('size', 'expr'),),
    ir.IRBlockReduce: (('value', 'expr'),),
    ir.IRBarrier: (),
    ir.IRThreadId: (),
    ir.IRPrint: (('args', 'exprs'),),
    ir.IRDimSize: (),
    ir.IRArrayExtent: (),
    ir.IRBoundsCheck: (('indices', 'exprs'), ('extents', 'exprs'), ('flat', 'expr'),
                       ('errors', 'expr')),
    ir.IRTextureSample: (('coords', 'exprs'),),
    ir.IRTableLoad: (('index', 'expr'),),
    ir.IRIndirectLoad: (('table', 'expr'), ('box', 'expr'), ('index', 'expr'),
                        ('like', 'expr')),
}

LIST_ROLES = {'functions', 'params', 'stmts', 'exprs'}
_COPY_ATOMIC = {type(None), bool, int, float, complex, str, bytes, range,
                type(Ellipsis), type(NotImplemented), ScalarType}


def clone_ir(root):
    """Deep-copy an IR graph, including annotations, with one identity memo.

    Registered nodes are plain attribute containers: avoid their generic
    reconstruction protocol, but copy every attribute, not just structural
    children. Lists/dicts use the same memo to preserve sharing and cycles.
    Other metadata retains Python's deepcopy protocol and ScalarType identity.
    Verification still rejects malformed structural cycles at pass boundaries.
    """
    memo = {}
    keep_alive = []
    memo[id(memo)] = keep_alive

    def clone(value):
        kind = type(value)
        if kind in _COPY_ATOMIC:
            return value
        identity = id(value)
        if identity in memo:
            return memo[identity]
        if kind in CHILD_FIELDS:
            result = object.__new__(kind)
            memo[identity] = result
            keep_alive.append(value)
            result.__dict__ = clone(vars(value))
        elif kind is list:
            result = []
            memo[identity] = result
            keep_alive.append(value)
            result.extend(clone(item) for item in value)
        elif kind is dict:
            result = {}
            memo[identity] = result
            keep_alive.append(value)
            for key, item in value.items():
                result[clone(key)] = clone(item)
        else:
            result = copy.deepcopy(value, memo)
        return result

    try:
        return clone(root)
    finally:
        # Break the recursive closure's self-reference so its memo releases
        # both graphs immediately rather than waiting for cyclic collection.
        clone = None


def shallow_copy(node):
    """A new node of ``node``'s kind with the same attributes, as ``copy.copy``
    makes it: IR nodes are plain attribute containers (``clone_ir`` relies on it
    too), so this skips the generic copy protocol, which cost a third of
    renaming a kernel's bindings for a GPU."""
    new = object.__new__(type(node))
    new.__dict__.update(node.__dict__)
    return new


def child_fields(node):
    """Return the declared structural fields, rejecting unregistered nodes."""
    try:
        return CHILD_FIELDS[type(node)]
    except KeyError:
        raise TypeError(f'Unknown IR node: {type(node).__name__}') from None


def walk_ir(root):
    """Yield nodes in preorder, accepting a node or a list/tuple of nodes.

    An explicit stack, not nested generators: a recursive generator hands each
    node up through one ``yield from`` per level, so a deep tree (inlined
    device functions nest deeply) cost time in proportion to its depth per
    node. A node's children are read when the walk reaches it, as before."""
    active = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if type(node) is _Leave:
            active.discard(node.identity)
            continue
        identity = id(node)
        if identity in active:
            raise ValueError('Cycle in IR tree')
        if isinstance(node, (list, tuple)):
            active.add(identity)
            stack.append(_Leave(identity))
            stack.extend(reversed(node))
            continue
        fields = child_fields(node)
        yield node
        active.add(identity)
        stack.append(_Leave(identity))
        for name, role in reversed(fields):
            value = getattr(node, name)
            if role == 'optional_expr' and value is None:
                continue
            stack.append(value)


class _Leave:
    """``walk_ir``'s mark that a node's subtree is done: it leaves the ancestors."""

    __slots__ = ('identity',)

    def __init__(self, identity):
        self.identity = identity


def substitute_ir(root, replace):
    """``root`` with nodes replaced, copying only the nodes above a replacement.

    ``replace(node)`` returns a replacement, or None to keep the node and look
    inside it. A node with no replacement below it is returned as it is (the
    same object); one with a replacement below is a shallow copy with the new
    children. Nothing is changed in place, so a shared node is rewritten only
    where it is reached, as ``transform_ir(..., copy_nodes=True)`` does, without
    copying the subtrees that do not change.
    """
    active = set()

    def visit(node):
        if node is None:
            return None
        if isinstance(node, list):
            out = None
            for k, item in enumerate(node):
                new = visit(item)
                if new is not item:
                    if out is None:
                        out = node[:k]
                    out.append(new)
                elif out is not None:
                    out.append(item)
            return node if out is None else out
        replacement = replace(node)
        if replacement is not None:
            return replacement
        identity = id(node)
        if identity in active:
            raise ValueError('Cycle in IR tree')
        active.add(identity)
        try:
            copied = None
            for name, _ in child_fields(node):
                child = getattr(node, name)
                new = visit(child)
                if new is not child:
                    if copied is None:
                        copied = shallow_copy(node)
                    setattr(copied, name, new)
            return node if copied is None else copied
        finally:
            active.remove(identity)

    try:
        return visit(root)
    finally:
        visit = None                    # the closure's self-reference, as clone_ir's


def transform_ir(root, rewrite, *, copy_nodes=False):
    """Rewrite nodes in postorder, mutating structural children in place.

    ``rewrite(node)`` returns the original or a replacement node. New
    replacement children are not visited again. Node metadata is preserved.
    ``copy_nodes=True`` shallow-copies each occurrence before rewriting its
    children, for substitutions whose mappings depend on statement order.
    """
    active = set()

    def visit(node):
        if node is None:
            return None
        identity = id(node)
        if identity in active:
            raise ValueError('Cycle in IR tree')
        active.add(identity)
        try:
            if isinstance(node, list):
                return [visit(item) for item in node]
            fields = child_fields(node)
            if copy_nodes:
                node = shallow_copy(node)
            for name, _ in fields:
                setattr(node, name, visit(getattr(node, name)))
            return rewrite(node)
        finally:
            active.remove(identity)

    try:
        return visit(root)
    finally:
        # ``visit`` refers to itself through its closure: a cycle that held
        # ``rewrite`` and what it closes over -- in variant resolution the call's
        # arrays, which outlived the call until the next collection (a contour's
        # 19 MiB of counts at 5M cells, #318).
        visit = None
