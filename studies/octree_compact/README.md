# A compact octree: the study behind plan #716

`OctreeDataSet` stored the way VTK's hyper tree grid stores trees, laid out for
kernels (`compact.py`), against today's storage on Deep Water Impact step 15159
(93.6M nodes). The results are in plan #716 (`docs/design/plans/octree-compact.md`)
and in the `*.json` files here, from an M1 Max's CPU (8 threads) and Metal.

## The data

The scripts read `o15159.npz` (the octree: tree, level, key, the `tev` field and the
root axes, 2.4 GB) from `$OCTREE_BENCH` (default `~/octree-bench`). `dump.py` makes
it from the Deep Water Impact ADIOS2 file of step 15159:

    python dump.py pv_insitu_15159.bp $OCTREE_BENCH/o15159.npz

## The scripts

Run from this directory with the branch's packages on `PYTHONPATH`, the device as
the first argument (`cpu`, `metal`, `cuda`, `hip`, `level_zero`).

| Script | What it measures |
|---|---|
| `check.py DEVICE` | the compact forest against today's: the same leaf for random points, each node's parent and place (random hyper tree grids; needs VTK) |
| `bench.py DEVICE` | memory, leaf lookups, `average_up`, a neighbour-heavy kernel |
| `split.py DEVICE`, `why.py DEVICE` | the neighbour kernel's parts; lookups at neighbour points by layout and order |
| `render_bench.py DEVICE check` | the compact renderer's pictures against `OctreeRenderer`'s (random octrees) |
| `render_bench.py DEVICE dwi [MODES]` | frame times and memory, `leaf,corners,coded,tents` |
| `direct.py DEVICE` | the direct leaf-to-leaf march |
| `breakdown.py DEVICE` | every array the compact renderer holds, by name |
