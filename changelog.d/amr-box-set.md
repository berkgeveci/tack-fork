### Added

- An AMR hierarchy's box set: `AMRDataSet.box_set()` gives the hierarchy's image
  boxes as one `DataSet` over a new `BoxSetTopology`, every box's cells and points
  end to end, the fields and marks joined, refined cells masked, positions implicit,
  so any filter runs over every box in one launch. `threshold`, `magnitude` and
  `cell_centers` take an `AMRDataSet` and run over it, giving what they give box by
  box, joined in the boxes' order: on AMR-Wind's 183M cells over 15,598 boxes, a
  threshold takes 0.43 s against 13.6 s box by box on the CPU, 0.85 s against 86 s
  on Metal. Over MPI ranks each rank's box set holds its own boxes.

### Changed

- A filter that does not take an `AMRDataSet` refuses one by its name, saying which
  filters do and how to run it on the box set or box by box, instead of failing with
  an `AttributeError`. Tack-core's `on_inputs_device` asks a first argument whose
  class has `_check_call(obj, name)` before running a function.
