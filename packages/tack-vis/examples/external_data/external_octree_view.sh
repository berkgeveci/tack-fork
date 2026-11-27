#!/bin/zsh
# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
# A Tack octree through a VTK pipeline as a vtkExternalDataObject (prototype), on
# the VTK build with vtkExternalDataObject and the WebGPU Python volume mapper.
W=~/Work/tack/tack-octree-filters
V=/usr/local/scratch/builds/VTK/external-data-object
B=/usr/local/scratch/builds/webgpu-perf
octree=/Volumes/T7/deepwaterimpact/bp_preview/L2/pv_insitu_15159.bp
if [[ $# -ge 1 && $1 != --* ]]; then octree=$1; shift; fi
export PYTHONPATH=$V/lib/python3.13/site-packages:$W/packages/tack-core/src:$W/packages/tack-vis/src
export DYLD_LIBRARY_PATH=$B/dawn-install/lib:$B/slangkit-install/lib
cd ${0:A:h} && exec uv run --project ~/Work/tack/tack --no-sync \
    --with pyobjc-framework-Metal --with pyobjc-framework-MetalKit --with adios2 \
    python -u external_octree_view.py $octree "$@"
