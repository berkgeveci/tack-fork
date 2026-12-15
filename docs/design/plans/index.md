# Plans

A plan is written before work that has decisions in it: a change of API,
work that spans several pull requests, or a choice between designs that
reviewers should weigh in on before the code exists. Bug fixes and small
features do not need one.

Each plan is a page here, proposed in a pull request of its own, so that
reviewers can comment on any line of it and suggest changes. Merging the pull
request accepts the plan. The pull requests that carry it out then link the
plan, and their review asks two questions: is this what the plan called for,
and is the risk acceptable? When the work is done, its plan records how it
came out (the measurements, what changed on the way) and its status says so.

A plan opens with its status, its issue and its date:

- **Proposed**: in review, in its own pull request.
- **Accepted**: merged; the work is under way.
- **Done**: carried out; the plan records the outcome.
- **Superseded**: replaced, by the plan it names.

Each decision in a plan is numbered (D1, D2, ...) and carries a
recommendation, so a review can answer "yes", "no" or "other" per decision.

## Plans

| Plan | Issue | Status |
|---|---|---|
| [Cut filters' memory](cut-filters-memory.md) | [#318](https://github.com/Kitware/tack/issues/318) | Accepted |
| [Inspecting device-class objects](inspect-template.md) | [#324](https://github.com/Kitware/tack/issues/324) | Done |
| [Mutation rules, stage 1](mutation-rules.md) | [#323](https://github.com/Kitware/tack/issues/323) | Accepted |
| [Field quantities](field-quantities.md) | [#467](https://github.com/Kitware/tack/issues/467) | In progress |
| [Filters over an AMR hierarchy at once](amr-box-sets.md) | [#372](https://github.com/Kitware/tack/issues/372) | Proposed |
| [Device memory: copies, accounting and spilling](device-memory.md) | [#469](https://github.com/Kitware/tack/issues/469), [#387](https://github.com/Kitware/tack/issues/387) | Proposed |
| [Finite-difference data](finite-difference-data.md) | [#321](https://github.com/Kitware/tack/issues/321) | Proposed |
| [Public quadrature](public-quadrature.md) | [#544](https://github.com/Kitware/tack/issues/544) | Proposed |
| [VTK wrappers of one's own filters](vtk-wrappers-of-ones-own.md) | [#546](https://github.com/Kitware/tack/issues/546) | Proposed |
| [Clip and isovolume of structured grids by their edges](structured-clip.md) | [#573](https://github.com/Kitware/tack/issues/573) | In progress |
| [Mixed cells](mixed-cells.md) | [#307](https://github.com/Kitware/tack/issues/307) | Done |
| [Crack-free isosurfaces of AMR hierarchies](amr-crack-free-isosurfaces.md) | [#557](https://github.com/Kitware/tack/issues/557) | Proposed |
| [AMR filters that need neighbours](amr-neighbour-filters.md) | [#580](https://github.com/Kitware/tack/issues/580) | Proposed |
| [AMR box sets over per-box arrays](box-set-tables.md) | [#583](https://github.com/Kitware/tack/issues/583) | Proposed |
| [Reading Fides data](fides-reader.md) | | Proposed |
