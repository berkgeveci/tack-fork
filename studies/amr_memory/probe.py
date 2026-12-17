import numpy as np
from mpi4py import MPI

import tack
import tack.dataset as td
from tack import communication as tc
from tack.io.amrex import read_plotfile

comm = MPI.COMM_WORLD
amr = read_plotfile("/Volumes/T7/data/plt255900", ["velocityx", "velocityy", "velocityz", "temperature", "q_criterion"],
                    world=tc.World(comm), partition="space", dtype=tack.f32)
names = list(next(iter(amr))[1].fields)
out = {"fields": names, "levels": amr.num_levels, "live_MB": tack.memory_info().live / 1e6}
for f in ("temperature", "q_criterion"):
    s = td.statistics(amr, f)
    out[f] = (float(s.min), float(s.max), float(s.mean), float(np.sqrt(s.m2 / s.n)))
if comm.rank == 0:
    print(out, flush=True)
