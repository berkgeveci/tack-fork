"""Where the GPU memory goes: AMR-Wind with separate per-box arrays, copy or table."""
import gc, os, subprocess, sys
sys.path.insert(0, os.environ["AMREX_READER"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile
import tack, tack.dataset as td
from tack.dataset import box_set as bs
from tack.interop.vtk import vtk_to_dataset
from tack.runtime import memory_stats
from table_study import rebuilt

tack.set_default_device("cuda")
S, V = "mag_vorticity", "velocity"


def show(label):
    gc.collect(); tack.sync()
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    print(f"  {label:<34} tack current {memory_stats.live() / 2**30:.2f} GiB, nvidia {used}", flush=True)


bs._TABLES = sys.argv[1] == "1"
amr = vtk_to_dataset(read_plotfile(os.environ["AMRWIND_PLOT"], fields=[S, V]), copy=True)
show("read")
amr = rebuilt(amr, [S, V], "separate")
show("separate arrays")
s = amr.box_set([S, V]); show("box set")
print("  ", type(s.fields[S].values).__name__)
del s; show("box set dropped")
out = td.magnitude(amr, V); del out; show("after magnitude")
start = memory_stats.reset_peak()
out = td.threshold(amr, S, 20.0, 1e30); print("   cells", out.num_cells); del out
print(f"   threshold's peak above the start: {(memory_stats.peak() - start) / 2**30:.2f} GiB")
show("after threshold")
