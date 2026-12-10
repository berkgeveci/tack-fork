"""AMR-Wind on the CPU: filters over the box set when each box holds its own arrays,
joined by a copy (current) or read through a table of addresses (prototype).

    table_time.py LAYOUT TABLES      LAYOUT: joined | separate | fab;  TABLES: 0 | 1
"""
import gc
import os
import sys
import time

sys.path.insert(0, os.environ.get("AMREX_READER", os.path.expanduser("~/Work/amrex-reader")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import numpy as np

import tack
import tack.dataset as td
from tack.dataset import box_set as bs
from tack.interop.vtk import vtk_to_dataset
from tack.runtime import memory_stats

from table_study import rebuilt

layout, tables = sys.argv[1], sys.argv[2] == "1"
DEVICE = os.environ.get("TACK_TIME_DEVICE", "cpu")
tack.set_default_device(DEVICE)
S, V = "mag_vorticity", "velocity"
amr = vtk_to_dataset(read_plotfile(os.environ.get("AMRWIND_PLOT", os.path.expanduser("~/Data/amrwind/plt255900")),
                                   fields=[S, V]), copy=True)
if layout != "joined":
    t = time.perf_counter()
    amr = rebuilt(amr, [S, V], layout)
    gc.collect()
    print(f"  ({layout} arrays made in {time.perf_counter() - t:.1f} s)", flush=True)
bs._TABLES = tables
cut = 20.0


def timed(label, call, repeat=4):
    rows = []
    for k in range(repeat):
        gc.collect()
        start = memory_stats.reset_peak()
        t = time.perf_counter()
        out = call()
        tack.sync()
        ms = 1e3 * (time.perf_counter() - t)
        rows.append((ms, (memory_stats.peak() - start) / 2**30))
    times = " / ".join(f"{ms:.0f}" for ms, _ in rows)
    print(f"  {label:<26} {times} ms   peak {rows[0][1]:.2f} / {rows[-1][1]:.2f} GiB",
          flush=True)
    return out


print(f"[{DEVICE}{' ' + os.environ.get('TACK_METAL_INDIRECT', 'use') if DEVICE == 'metal' and tables else ''}] {layout}, {'table' if tables else 'copy'}{', in place' if os.environ.get('TACK_TABLES_IN_PLACE') else ''}{', by box' if tables and os.environ.get('TACK_TABLES_BY_BOX', '1') == '1' else ''}", flush=True)
s = timed("box_set (join)", lambda: amr.box_set([S, V]), repeat=2)
print(f"  field types: {type(s.fields[S].values).__name__}, "
      f"{type(s.fields[V].values).__name__}", flush=True)
out = timed("threshold", lambda: td.threshold(amr, S, cut, 1e30))
print(f"    {out.num_cells} cells", flush=True)
out = timed("magnitude (velocity)", lambda: td.magnitude(amr, V))
print(f"    sum {float(out.values.numpy().sum()):.10e}", flush=True)
out = timed("integrate", lambda: td.integrate(amr, [S]))
out = timed("project to points", lambda: td.project(amr, S, td.H1))
print(f"    sum {float(out.values.numpy().sum()):.10e}", flush=True)
