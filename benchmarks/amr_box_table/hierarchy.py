"""A synthetic hierarchy of ~AMR-Wind's box count: strip it, complete it, compare."""
import resource, sys, time
import numpy as np, tack, tack.dataset as td
from tack.dataset import Ghosts
from tack.dataset._amr_leaves import _meeting, _without, completed
from tack.dataset.amr import in_device_buffers
rng = np.random.default_rng(0)
def tiles(n, size):
    g = np.stack(np.meshgrid(*[np.arange(0, n, s) for s in size], indexing="ij"), -1).reshape(-1, 3)
    return np.stack([g, g + size], 1).astype(np.int64)
l0 = tiles(128, np.array([8, 8, 8]))
l1 = tiles(256, np.array([16, 8, 8])); l1 = l1[rng.random(len(l1)) < 0.45]
l2 = tiles(512, np.array([8, 8, 16]))
i, j, v = _meeting(l2 // 2, l1, 3)
inside = np.bincount(i, v, len(l2)) == 4 * 4 * 8
l2 = l2[inside & (rng.random(len(l2)) < 0.25)]
nested = [l0, l1, l2]
def strip(b, finer):
    i, j, _ = _meeting(b, finer // 2, 3)
    out = []
    order = np.argsort(i, kind="stable"); i, j = i[order], j[order]
    for k in range(len(b)):
        a, e = np.searchsorted(i, [k, k + 1])
        out.extend(_without(b[k], (finer // 2)[j[a:e]], 3) if e > a else [b[k]])
    return np.array(out).reshape(-1, 2, 3)
leaves = [strip(l0, l1), strip(l1, l2), l2]
print("nested", [len(b) for b in nested], "leaves", [len(b) for b in leaves], flush=True)
def box(b, h):
    n = b[1] - b[0]; dims = tuple(int(x) + 1 for x in n)
    t = td.StructuredTopology(dims, offset=tuple(int(x) for x in b[0]))
    out = td.DataSet(t, tack.arrays.UniformCoordinates(dims, origin=tuple(b[0] * h), spacing=(h,) * 3))
    x, y, z = [(np.arange(b[0, a], b[1, a]) + 0.5) * h for a in range(3)]
    c = (np.sin(x)[None, None] + (y ** 2)[None, :, None] + z[:, None, None]).ravel().astype(np.float32)
    out.fields["c"] = td.Field(td.Constant(out), tack.array(c))
    out.fields["v"] = td.Field(td.Constant(out), tack.array(np.stack([c, c, c], 1), tack.vec3(tack.f32)))
    return out
t = time.perf_counter()
given = [[box(b, 0.5 ** l) for b in bs] for l, bs in enumerate(leaves)]
in_device_buffers(given)
print(f"leaves made {time.perf_counter()-t:.1f} s", flush=True)
import tack.dataset._amr_leaves as m
real = m.completed
def timed(*a):
    t = time.perf_counter(); r = real(*a); print(f"  box lists {time.perf_counter()-t:.2f} s"); return r
m.completed = timed
for name in ("_average",):
    f = getattr(m, name)
    def g(*a, f=f, name=name):
        t = time.perf_counter(); r = f(*a); print(f"  {name} {time.perf_counter()-t:.2f} s"); return r
    setattr(m, name, g)
for _ in range(2):
    t = time.perf_counter(); amr = td.AMRDataSet.from_leaves(given, (2, 2))
    print(f"from_leaves {time.perf_counter()-t:.2f} s")
if "--profile" in sys.argv:
    import cProfile, pstats
    p = cProfile.Profile(); p.enable(); td.AMRDataSet.from_leaves(given, (2, 2)); p.disable()
    pstats.Stats(p).sort_stats("cumtime").print_stats(28)
print("boxes", [len(amr.boxes(l)) for l in range(3)], "added", [int(amr.added(l).sum()) for l in range(3)])
cells = [np.prod(amr.boxes(l)[:, 1] - amr.boxes(l)[:, 0], axis=1) for l in range(3)]
print("cells", [int(c.sum()) for c in cells], "added", [int(c[amr.added(l)].sum()) for l, c in enumerate(cells)],
      "nested", [int(np.prod(b[:, 1] - b[:, 0], axis=1).sum()) for b in nested])
t = time.perf_counter()
same = td.AMRDataSet(in_device_buffers([list(p) for p in amr.levels]), (2, 2))
print(f"the constructor alone, same boxes {time.perf_counter()-t:.2f} s")
def dense(h, l):
    n = 128 << l; out = np.full((n,) * 3, np.nan, np.float32)
    for b in h.levels[l]:
        o = b.topology.offset; e = [k - 1 for k in b.topology.point_dims]
        out[o[2]:o[2]+e[2], o[1]:o[1]+e[1], o[0]:o[0]+e[0]] = b.fields["c"].values.numpy().reshape(e[::-1])
    return out
whole = td.AMRDataSet(in_device_buffers([[box(b, 0.5 ** l) for b in bs] for l, bs in enumerate(nested)]), (2, 2))
t = time.perf_counter(); td.average_down(whole, "c"); print(f"average_down of the nested one, one field {time.perf_counter()-t:.2f} s")
for l in range(2):
    a, b = dense(amr, l), dense(whole, l)
    print("level", l, "same cells", bool((np.isnan(a) == np.isnan(b)).all()), "largest difference", float(np.nanmax(np.abs(a - b))))
print("peak", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, "GB")
