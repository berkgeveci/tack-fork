"""Small check: filters over the box set of separate and FAB-held arrays, joined
(copy) against a table, equal."""
import os, sys
import numpy as np
import tack
import tack.dataset as td
from tack.dataset import box_set as bs
sys.path.insert(0, os.path.dirname(__file__))
from table_study import rebuilt

tack.set_default_device("cpu")
tack.set_default_float(tack.f64)
amr = td.amr_gaussian_pulse()
print([n for n in next(iter(amr))[1].fields], amr.num_levels, sum(1 for _ in amr))
box0 = next(iter(amr))[1]
name = next(n for n, f in box0.fields.items() if isinstance(f.space, td.Constant))
# a vector cell field too
amr = amr.with_field("v", td.Field(td.Constant(amr.box_set([])),
      tack.array(np.random.default_rng(1).random((amr.box_set([]).num_cells, 3)), tack.vec(3, tack.f64))))

def run(a):
    out = {}
    s = a.box_set([name, "v"])
    out["fieldtype"] = (type(s.fields[name].values).__name__, type(s.fields["v"].values).__name__)
    lo = float(np.median(s.fields[name].values.numpy()) if False else 0); out["thr"] = td.threshold(a, name, THR, 1e9).num_cells
    out["mag"] = td.magnitude(a, "v").values.numpy()
    out["int"] = td.integrate(a, [name]).fields[name].values.numpy() if hasattr(td.integrate(a, [name]), "fields") else None
    out["proj"] = td.project(a, name, td.H1).values.numpy()
    return out

THR = float(np.median(amr.box_set([name]).fields[name].values.numpy()))
base = run(amr)
for layout in ("separate", "fab"):
    for tables in (False, True):
        a = rebuilt(amr, [name, "v"], layout)
        bs._TABLES = tables
        r = run(a)
        same = all(np.array_equal(np.asarray(base[k]), np.asarray(r[k])) for k in base if k != "fieldtype")
        print(layout, "tables" if tables else "copy", r["fieldtype"], "same:", same, r["thr"])
