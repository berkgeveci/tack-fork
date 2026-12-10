"""Small check: filters over the box set of separate and FAB-held arrays, joined
(copy) against a table, equal."""
import os, sys
import numpy as np
import tack
import tack.dataset as td
from tack.dataset import box_set as bs
sys.path.insert(0, os.path.dirname(__file__))
from table_study import rebuilt

DEVICE = os.environ.get("TACK_CHECK_DEVICE", "cpu")
FLOAT = tack.f32 if DEVICE == "metal" else tack.f64
tack.set_default_device(DEVICE)
tack.set_default_float(FLOAT)
amr = td.amr_gaussian_pulse()
print([n for n in next(iter(amr))[1].fields], amr.num_levels, sum(1 for _ in amr))
box0 = next(iter(amr))[1]
name = next(n for n, f in box0.fields.items() if isinstance(f.space, td.Constant))
# a vector cell field too
amr = amr.with_field("v", td.Field(td.Constant(amr.box_set([])),
      tack.array(np.random.default_rng(1).random((amr.box_set([]).num_cells, 3)).astype(np.float32 if FLOAT is tack.f32 else np.float64), tack.vec(3, FLOAT))))

def run(a):
    out = {}
    s = a.box_set([name, "v"])
    out["fieldtype"] = (type(s.fields[name].values).__name__, type(s.fields["v"].values).__name__)
    lo = float(np.median(s.fields[name].values.numpy()) if False else 0); out["thr"] = td.threshold(a, name, THR, 1e9).num_cells
    out["mag"] = td.magnitude(a, "v").values.numpy()
    r = td.integrate(a, [name]); out["int"] = (r.measure, dict(r.values)[name] if isinstance(r.values, dict) else r.values)
    out["proj"] = td.project(a, name, td.H1).values.numpy()
    return out

THR = float(np.median(amr.box_set([name]).fields[name].values.numpy()))
import importlib; M, I, F, P = (importlib.import_module("tack.dataset.algorithms." + m) for m in ("magnitude", "integrate", "_amr_faces", "project"))
calls = {}
def counting(mod, name):
    k = getattr(mod, name)
    def wrapped(*a, **kw):
        calls[name] = calls.get(name, 0) + 1
        return k(*a, **kw)
    setattr(mod, name, wrapped)
for mod, kname in ((M, "_magnitudes_by_box"), (I, "_weighted_chunks_by_box"), (F, "_means_across_faces_by_box"), (P, "_cell_means_at_points_by_box")):
    counting(mod, kname)
base = run(amr)
print("base int", base["int"])
for layout in ("separate", "fab"):
    for tables in (False, True):
        a = rebuilt(amr, [name, "v"], layout)
        bs._TABLES = tables
        r = run(a)
        same = all(np.array_equal(np.asarray(base[k], dtype=object if k == "int" else None), np.asarray(r[k], dtype=object if k == "int" else None)) for k in base if k != "fieldtype")
        print(layout, "tables" if tables else "copy", r["fieldtype"], "same:", same, r["thr"], dict(calls)); calls.clear()
