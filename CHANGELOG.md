# Changelog

## 2.1.0 (December 2026)

### Added

- A new method, CNOT blocks: trained circuits for a chain of qubits in which every CNOT brings four free
  angles. It needs fewer CNOTs than the layered variational circuit and no routing.
- `qstateprep prepare` finds the best circuit for your own state on a given device and saves it as
  OpenQASM 3 or QPY.
- `qstateprep measure` runs that circuit and estimates its fidelity from measurements, on a simulated
  device or on a real one from IBM.
- Targets with nine and ten qubits.
- The energy of the Ising states and the mean of the smooth distributions, computed from the noisy state.
- An interactive page with the results in `docs/`.

### Changed

- `qstateprep compare` also accepts a file with your own state.
- The trainability experiment counts CNOTs and covers both kinds of trained circuits.

## 2.0.1 (December 2026)

- Added the MIT licence.

## 2.0.0 (December 2026)

Rewritten from scratch. The notebook is replaced by a Python package with tests and one command that
reproduces every number. The old files are still available under the tag `V1.0`.

### Problems in the first version that changed its results

- Circuits were compiled with optimisation level 0. For five random qubits this gave the exact
  method 122 CNOTs where 46 are enough, and more than halved its fidelity.
- The variational training stopped after 80 COBYLA evaluations and never converged. At depth 4 on
  five qubits it reached an ideal fidelity of about 0.49; the same circuit can reach 0.96.
- Qubits that wait for others were treated as noise free.
- The measurement fidelity gave pure noise a score of about 0.89 on random states.
- The input scaling of the encoders worked per sample, so different inputs such as (0.1, 0.2, 0.3)
  and (10, 20, 30) produced the same state.
- The hand-written state preparation used one multi-controlled gate per tree node: 578 CNOTs for
  five qubits where the multiplexed form needs 30 for the same real state.
- Three of the listed methods were the same circuit under different names.
- Most comparisons rested on a single random state.

### Added

- Preparation methods: multiplexed rotations, Schmidt decomposition, low-rank Schmidt, matrix
  product states, sparse preparation, and variational training with exact gradients.
- Device models cut from three IBM calibration snapshots, with idle noise and gate timing.
- Four families of target states, 20 targets per setting and bootstrap confidence intervals.
- An error estimate from calibration data that picks the method without simulating it.
- Command line tool, test suite, continuous integration and a new report.

### Removed

- The notebook, its exported report and its figures, from the current files only. They stay available
  under the tag `V1.0`.

## 1.0 (February 2026)

Course project as handed in: one Jupyter notebook with a PDF export.
