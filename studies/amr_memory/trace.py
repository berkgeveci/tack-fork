"""What makes up a call's peak: every Tack allocation recorded with the first frame in
tack.dataset (or tack.algorithms, tack.io) that asked for it, freed ones dropped; at
each new peak (by 1 MB or more) the live allocations grouped by site."""
import sys
import weakref

from tack.runtime import memory_stats

_live = {}
_state = {"now": 0, "peak": 0, "at_peak": {}}
_plain = memory_stats.counted


def _site():
    f = sys._getframe(2)
    first = None
    while f is not None:
        name = f.f_code.co_filename
        if "/tack/dataset/" in name or "/tack/algorithms/" in name or "/tack/io/" in name:
            short = name.split("/tack/", 1)[1]
            return f"{short}:{f.f_lineno} {f.f_code.co_name}"
        if first is None and "/tack/" not in name:
            first = f"{name.rsplit('/', 1)[-1]}:{f.f_lineno}"
        f = f.f_back
    return first or "?"


def _gone(ref):
    nbytes, _ = _live.pop(ref, (0, None))
    _state["now"] -= nbytes


def _counted(backend, buffer, copy=False):
    out = _plain(backend, buffer, copy)
    nbytes = int(buffer.nbytes)
    if nbytes >= 4096:
        _live[weakref.ref(buffer, _gone)] = (nbytes, _site())
        _state["now"] += nbytes
        if _state["now"] > _state["peak"] + (1 << 20):
            _state["peak"] = _state["now"]
            by = {}
            for size, site in _live.values():
                n, c = by.get(site, (0, 0))
                by[site] = (n + size, c + 1)
            _state["at_peak"] = by
    return buffer


def start():
    _live.clear()
    _state.update(now=0, peak=0, at_peak={})
    memory_stats.counted = _counted


def stop(n=10):
    memory_stats.counted = _plain
    top = sorted(_state["at_peak"].items(), key=lambda kv: -kv[1][0])[:n]
    return _state["peak"], [(site, size, count) for site, (size, count) in top]
