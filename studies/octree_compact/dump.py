# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Step 15159's octree from the study's ADIOS2 file to NumPy (study venv, adios2)."""
import sys, time
import numpy as np
from adios2 import Stream
path, out = sys.argv[1], sys.argv[2]
t = time.perf_counter()
with Stream(path, "r") as s:
    for _ in s.steps():
        axes = [np.asarray(s.read_attribute(f"roots/{a}"), np.float64) for a in "xyz"]
        names = [n for n in s.read_attribute("fields") if n]
        info = s.all_blocks_info("block_nodes")[0]
        parts = {k: [] for k in ("tree", "level", "key", "marks", "tev", "v02")}
        for b in range(len(info)):
            if int(info[b]["Min"]) == 0:
                continue
            for k in parts:
                parts[k].append(s.read(k, block_id=b))
        break
arrays = {k: np.concatenate(v) for k, v in parts.items()}
print("fields in file:", names, {k: (v.shape, v.dtype) for k, v in arrays.items()},
      [len(a) for a in axes], f"{time.perf_counter() - t:.1f} s")
np.savez(out, ax=axes[0], ay=axes[1], az=axes[2], **arrays)
