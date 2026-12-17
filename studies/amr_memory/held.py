"""What an object holds in memory: every NumPy array and Tack array reachable from it,
each block of memory counted once (by address), grouped by the attribute path that
first reaches it (indices folded)."""
import bisect
import re

import numpy as np

import tack


def _blocks(a):
    if isinstance(a, np.ndarray):
        if a.nbytes == 0:
            return []
        base = a
        while isinstance(getattr(base, "base", None), np.ndarray):
            base = base.base
        return [(base.__array_interface__["data"][0], base.nbytes, "numpy")]
    out = []
    comps = getattr(a, "components", None)
    for c in (comps or [a]):
        b = getattr(c, "_buffer", None)
        if b is None:
            continue
        try:
            out.append((int(b.address), int(b.nbytes), "tack"))
        except Exception:
            out.append((id(b), int(getattr(b, "nbytes", 0)), "tack"))
    return out


def held(obj, root="d", depth_max=14):
    seen_obj, seen_mem, out = set(), {}, {}

    starts, ends = [], []                   # disjoint covered ranges, sorted

    def cover(s, e):
        # The bytes of [s, e) not covered yet, and covers them.
        i = bisect.bisect_right(ends, s)
        new = e - s
        lo, hi = s, e
        j = i
        while j < len(starts) and starts[j] < e:
            new -= max(0, min(e, ends[j]) - max(s, starts[j]))
            lo, hi = min(lo, starts[j]), max(hi, ends[j])
            j += 1
        starts[i:j] = [lo]
        ends[i:j] = [hi]
        return new

    def note(path, a):
        for addr, nbytes, kind in _blocks(a):
            extra = cover(addr, addr + nbytes) if nbytes else 0
            if extra:
                key = (re.sub(r"\[[^\]]*\]", "[]", path), kind)
                out[key] = out.get(key, 0) + extra

    def walk(o, path, depth):
        if depth > depth_max or id(o) in seen_obj:
            return
        if isinstance(o, (str, bytes, int, float, bool, complex, type(None), type)):
            return
        seen_obj.add(id(o))
        if isinstance(o, np.ndarray):
            note(path, o)
            return
        if isinstance(o, tack.Array):
            note(path, o)
            if not getattr(o, "components", None):
                return
        module = type(o).__module__ or ""
        if not isinstance(o, (dict, list, tuple, set, frozenset)) and not module.startswith(
                ("tack.dataset", "tack.arrays", "tack.io", "tack.lang", "tack.rendering")):
            return
        if isinstance(o, dict):
            items = [(f"{path}[{k}]", v) for k, v in o.items()]
        elif isinstance(o, (list, tuple, set, frozenset)):
            items = [(f"{path}[{i}]", v) for i, v in enumerate(o)]
        else:
            d = getattr(o, "__dict__", None)
            skip = ("_device", "device", "world", "_world", "comm", "backend", "_backend")
            items = ([(f"{path}.{k}", v) for k, v in d.items() if k not in skip]
                     if isinstance(d, dict) else [])
            for slot in getattr(type(o), "__slots__", ()) or ():
                if hasattr(o, slot):
                    items.append((f"{path}.{slot}", getattr(o, slot)))
        for p, v in items:
            walk(v, p, depth + 1)

    walk(obj, root, 0)
    return out
