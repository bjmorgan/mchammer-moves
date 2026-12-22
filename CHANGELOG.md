# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] - 2026-12-22

### Added

- Support for Python 3.15.

### Changed

- `icet` 4.0 or later is required. Its calculator holds the current
  configuration, so each ensemble needs its own calculator. Ensembles that
  share one get wrong energies, without an error.

### Removed

- The `data_container` argument of `CustomCanonicalEnsemble` and
  `CustomWangLandauEnsemble`, which `icet` 4.0 no longer accepts. Use
  `dc_filename`. If the file exists, `dc_filename` resumes the run from it
  and ignores `random_seed`, whereas `data_container` started a new run and
  overwrote the file.

### Fixed

- `CustomWangLandauEnsemble` counts a step whose move proposes nothing as a
  visit to the current energy bin. Leaving these steps out shifted
  `ln g(E)` by `ln(1 - p(E))`, where `p(E)` is the fraction of null proposals
  at energy `E`. Densities of states from earlier versions are affected if
  `p(E)` varies with energy. Correcting one needs `p(E)` resolved by energy.
  The `<move>_null_rate` columns average over the energies visited in each
  interval, so they estimate it only for runs in windows narrow enough that
  `p(E)` is nearly constant across each one. Otherwise, rerun the simulation.
  Canonical sampling is not affected.

## [0.6.1] - 2026-06-22

### Changed

- README install instructions now use the PyPI package
  (`pip install mchammer-moves`), replacing the editable-from-clone
  instructions.

## [0.6.0] - 2026-06-22

### Removed

- The `pt` optional-dependencies extra. `mchammer-pt` depends on
  `mchammer-moves`, so installing `mchammer-pt` is the supported way to
  obtain the parallel-tempering integration; the extra was redundant.
- The `mchammer-pt` test dependency from the `dev` extra. The
  Boltzmann-sampling tests no longer import `mchammer-pt`.

### Changed

- The Boltzmann-sampling tests are now self-contained: they drive the
  ensemble directly through a local test harness rather than borrowing
  `mchammer-pt`'s `assert_boltzmann_sampling`. `mchammer-moves` now has
  no runtime, test, or extras dependency on `mchammer-pt`, completing a
  one-directional dependency graph (`mchammer-pt` depends on
  `mchammer-moves`, never the reverse).

## [0.5.0] - 2026-06-19

### Removed

- `schedule` keyword argument from `CustomWangLandauEnsemble`. It mirrored the
  patched icet fork's Wang-Landau constructor (the same fork-only family as the
  `switch_mode` argument removed in 0.4.0) rather than adding behaviour of its
  own: the class has no 1/t engine and inherits `_update_entropy` from the base.
  `CustomWangLandauEnsemble` is now a drop-in replacement for the stock
  `WangLandauEnsemble` (halving Wang-Landau with custom moves). The 1/t schedule
  with custom moves remains available through
  `mchammer_pt.contrib.CoordinatedCustomWangLandauEnsemble`.

### Changed

- Relaxed the `icet` dependency from the patched bjmorgan fork to a plain
  `icet>=3.2`, now that the Wang-Landau adapter uses only the stock Wang-Landau
  API.

## [0.4.1] - 2026-06-01

### Changed

- Version bump only; no functional changes since v0.4.0. The `0.4.0`
  version string was set before `SitePermutation` was added and was
  installed from an untagged `main` in some environments, so a package
  reporting `0.4.0` may predate `SitePermutation`. Releasing the same
  code as `0.4.1` lets `pip` detect the upgrade.

## [0.4.0] - 2026-06-01

### Added

- `SitePermutation` move: applies a caller-supplied permutation of site
  occupations (each entry `i: j` means site `i` takes the occupation of
  site `j`), drawn uniformly from a configured list of operations. It
  covers reflections (for example across a `<100>` plane), point
  inversion, and proper or improper rotations of any order. An
  unconditional forward/inverse direction draw preserves detailed
  balance for non-involutions as well as involutions.
- `MoveDispatcher`: weighted move selection and per-move bookkeeping,
  shared by the ensemble adapters.
- `CustomWangLandauEnsemble`: a drop-in replacement for
  `mchammer.ensembles.WangLandauEnsemble` using the same weighted-move
  dispatch, with window-versus-Wang-Landau rejection classification.

### Changed

- Dropped the obsolete `switch_mode` keyword arguments from the
  Wang-Landau integration to track the upstream `mchammer` API.

## [0.3.0] - 2026-05-13

### Added

- `CyclicReflection` move: long-range reflection of the species pattern
  along an index cycle around a randomly-chosen pivot, complementing
  `CyclicShift`'s nearest-neighbour shifts.

## [0.2.0] - 2026-05-12

### Added

- Core framework: the `Move` abstract base class and
  `CustomCanonicalEnsemble`, a drop-in replacement for
  `mchammer.ensembles.CanonicalEnsemble` that draws moves from a
  user-supplied weighted list and tracks per-move acceptance.
- Built-in moves `PairSwap`, `MultiPairSwap`, `CyclicShift`, and
  `IndexSetSwap`, with per-move null-proposal tracking.
- Optional composition matching for `IndexSetSwap`, off by default.

### Changed

- Migrated to the `mchammer-pt` v0.2 `ensemble_cls=` API.

[0.7.0]: https://github.com/bjmorgan/mchammer-moves/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/bjmorgan/mchammer-moves/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/bjmorgan/mchammer-moves/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/bjmorgan/mchammer-moves/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/bjmorgan/mchammer-moves/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/bjmorgan/mchammer-moves/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/bjmorgan/mchammer-moves/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/bjmorgan/mchammer-moves/releases/tag/v0.2.0
