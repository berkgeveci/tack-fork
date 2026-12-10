### Added

- `finite_differences` takes an AMR hierarchy: over its box set grown by
  `order // 2` ghost cells, so the stencils cross box faces instead of turning
  one-sided there, each box's points (cells) as the box grown by `ghost_cells`
  gives them (AMR-Wind: order 2 in 2.6 s, order 4 in 3.1 s, against 9.4 and 50 s
  box by box).
- `AMRDataSet.box_set(layers=n)`: the hierarchy's ghost layer as one box set,
  `ghost_cells`' boxes end to end, without a dataset a box (AMR-Wind: 1.7 s
  against 3.2 s).
