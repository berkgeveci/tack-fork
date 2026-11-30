#!/bin/zsh
# Run cylinder_video.py on VTK's WebGPU build, Tack from the study worktree; on
# Metal (the default) uv adds the Metal bindings for this run only.
#   cylinder_video.sh --out DIR [--frames 960] [--steps 8] [--start 1600] ...
W=~/Work/tack/tack-octree-filters
V=/usr/local/scratch/builds/VTK/webgpu-python-volume-mapper
B=/usr/local/scratch/builds/webgpu-perf
export PYTHONPATH=$V/lib/python3.13/site-packages:$W/packages/tack-core/src:$W/packages/tack-vis/src
export DYLD_LIBRARY_PATH=$B/dawn-install/lib:$B/slangkit-install/lib
script=${0:A:h}/cylinder_video.py
if [[ " $* " == *" --device cpu"* ]]; then
    exec $W/.venv/bin/python -u $script "$@"
fi
cd $W && exec uv run --no-sync --with pyobjc-framework-Metal --with pyobjc-framework-MetalKit \
    python -u $script "$@"
