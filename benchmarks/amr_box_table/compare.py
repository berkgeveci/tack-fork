"""Prototype timings: python compare.py hierarchy.py (the box table against per-box datasets)."""
import sys, time, gc, tracemalloc
s = open(sys.argv[1]).read(); exec(s[:s.index("import tack.dataset._amr_leaves as m")])
from tack.communication import World
from tack.dataset._box_store import from_leaf_table, store_of
dev = tack.device("cpu")
def fields_of(given):
    every = [b for p in given for b in p]
    return [(n, "cells", tack.arrays._joined_view([b.fields[n].values for b in every]), None) for n in ("c", "v")]
flds = fields_of(given); assert all(f[2] is not None for f in flds)
table = lambda: from_leaf_table(td.AMRDataSet, leaves, 3, (0, 0, 0), (1, 1, 1), flds, (2, 2), given[0][0].dtype, dev, World())
def best(f, k=5):
    out = []
    for _ in range(k):
        gc.collect(); t = time.perf_counter(); r = f(); out.append(time.perf_counter() - t); del r
    return f"{sorted(out)[k // 2]:.3f}"
old, new = td.AMRDataSet.from_leaves(given, (2, 2)), table()
assert not new._store.made
# same values, marks and boxes
a, b = old.box_set(), new.box_set()
for n in ("c", "v"): assert np.array_equal(tack.arrays.materialize(a.fields[n].values).numpy(), b.fields[n].values.numpy()), n
for k in ("cells", "points"): assert np.array_equal(getattr(a.ghosts, k).numpy(), getattr(b.ghosts, k).numpy()), k
assert all(np.array_equal(old.boxes(l), new.boxes(l)) and np.array_equal(old.added(l), new.added(l)) for l in range(3))
v = b.fields["c"].values; mid = float((v.min() + v.max()) / 2)
ca, cb = td.contour(old, "c", mid), td.contour(new, "c", mid)
assert ca.num_cells == cb.num_cells and np.array_equal(ca.points.numpy() if hasattr(ca, "points") else ca.geometry.values.numpy(), cb.points.numpy() if hasattr(cb, "points") else cb.geometry.values.numpy())
print("same boxes, marks, values and contour:", cb.num_cells, "triangles; boxes made:", len(new._store.made))
from tack.dataset._box_store import from_leaf_boxes
boxed = lambda: from_leaf_boxes(td.AMRDataSet, given, (2, 2), World())
assert np.array_equal(boxed()._store.fields[1][2].numpy(), new._store.fields[1][2].numpy())
print("from_leaves of DataSets, table inside:", best(boxed))
def fresh(amr):
    def f():
        for k in ("_box_set_parts", "_box_set_joined", "_store_parts"): amr.__dict__.pop(k, None)
        return amr.box_set()
    return f
print("seconds              per-box   table")
print("from_leaves         ", best(lambda: td.AMRDataSet.from_leaves(given, (2, 2)), 3), best(table))
print("box_set, first      ", best(fresh(old)), best(fresh(new)))
print("box_set, again      ", best(old.box_set), best(new.box_set))
print("contour, crack-free ", best(lambda: td.contour(old, "c", mid)), best(lambda: td.contour(new, "c", mid)))
def edited():
    x = table(); [None for _ in x]; t = time.perf_counter(); assert x._store.intact(); return time.perf_counter() - t
print("checking every made box is unedited:", f"{edited():.3f}")
x = table(); box = x.levels[1][5]; box.fields["c"] = td.Field(td.Constant(box), tack.zeros((box.num_cells,)))
print("an edited box is seen:", store_of(x) is None, " and kept:", x.levels[1][5] is box)
u = x.levels[0][3]
del old, a, ca, x, box, u; gc.collect()
def every_box():
    gc.collect(); t = time.perf_counter(); y = table(); n = sum(1 for _ in y); return time.perf_counter() - t
print("table and then every box made:", f"{sorted(every_box() for _ in range(3))[1]:.2f}")
