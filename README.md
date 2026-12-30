# Quantum State Preparation Methods

[![tests](https://github.com/Olajide-Badejo/Quantum-State-Preparation-Methods/actions/workflows/tests.yml/badge.svg)](https://github.com/Olajide-Badejo/Quantum-State-Preparation-Methods/actions/workflows/tests.yml)

You have a quantum state written down as a list of amplitudes and a noisy quantum computer. Which
circuit gets you closest to that state?

An exact circuit is long, and every gate adds an error. A short circuit only aims for something close
to the target but suffers less on the way. This project compares eight methods on simulated IBM devices
for states of 3 to 10 qubits, picks a good one from calibration data alone, and gives you the circuit for
your own state as a file.

- **Report:** [report/report.pdf](report/report.pdf)
- **Interactive results:** [olajide-badejo.github.io/Quantum-State-Preparation-Methods](https://olajide-badejo.github.io/Quantum-State-Preparation-Methods/)

## Results

Fidelity after noise, best exact method / **best approximate method**, averaged over 20 states each (10 for
ten qubits). In both cases the method is picked from calibration data, before any simulation.

| Device | State | 4 qubits | 6 qubits | 8 qubits | 10 qubits |
|---|---|---|---|---|---|
| Sherbrooke | Random | 0.92 / **0.95** | 0.40 / **0.82** | 0.02 / **0.53** | 0.00 / **0.23** |
| Sherbrooke | Sparse | 0.96 / **0.97** | 0.57 / **0.89** | 0.03 / **0.72** | 0.00 / **0.53** |
| Sherbrooke | Ising | 0.92 / **0.97** | 0.53 / **0.95** | 0.05 / **0.89** | 0.00 / **0.82** |
| Sherbrooke | Smooth | 0.92 / **0.97** | 0.49 / **0.95** | 0.05 / **0.95** | 0.01 / **0.95** |
| Marrakesh | Random | 0.98 / **0.98** | 0.65 / **0.91** | 0.21 / **0.74** | 0.00 / **0.43** |
| Marrakesh | Sparse | 0.99 / **0.99** | 0.80 / **0.95** | 0.25 / **0.87** | 0.04 / **0.76** |
| Marrakesh | Ising | 0.98 / **0.99** | 0.74 / **0.97** | 0.30 / **0.95** | 0.01 / **0.92** |
| Marrakesh | Smooth | 0.98 / **0.99** | 0.70 / **0.97** | 0.29 / **0.97** | 0.18 / **0.96** |

![Fidelity against number of qubits](figures/benchmark.png)

- **Up to 4 qubits it hardly matters.** The two groups are nearly equal.
- **From 5 qubits on the approximate method won on every target**, 720 out of 720 up to 8 qubits and 160 out
  of 160 for 9 and 10.
- **The best circuits are short and fit the chip.** They are trained, use only gates between neighbouring
  qubits, and get four free angles out of every CNOT. For random 6-qubit states 32 CNOTs are enough to be exact,
  where theory says at least 29 are needed. The best standard construction ends up with 77
  once it is fitted to the chip.
- **That is also why exact synthesis never caught up** at 6 qubits, even with 1000 times less noise.
- **The answers get better too.** For 8-qubit Ising chains on Sherbrooke the energy is wrong by 78% with the best exact
  circuit and by 3.6% with the best approximate one.
- **Calibration data are enough to choose.** Picking the circuit with the highest estimated fidelity lost
  0.001 on average compared with the best choice in hindsight.

![Error of the energy and of the mean](figures/answers.png)

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Olajide-Badejo/Quantum-State-Preparation-Methods.git
cd Quantum-State-Preparation-Methods
python -m venv qc
source qc/bin/activate        # Windows: qc\Scripts\activate
pip install -e ".[dev]"
```

`requirements-lock.txt` lists the exact versions used for the published results.

## Use

**Get a circuit for your own state.** Put the amplitudes in a `.npy` file, or in a text file with one number
per line. The command tries all methods, predicts their fidelity from calibration data, and saves the best
circuit as OpenQASM 3:

```bash
qstateprep prepare state.npy --device sherbrooke --out circuit.qasm
qstateprep prepare histogram.csv --probabilities --out circuit.qasm   # load a distribution
```

Add `--compiled` to get the circuit in the native gates of the device. Without a file, `--family` and
`--qubits` choose one of the built-in states.

**Run it and measure the fidelity.** A real device does not show its state, so the fidelity is estimated
from measurements in randomly drawn bases:

```bash
qstateprep measure --family ising --qubits 5             # simulated device
qstateprep measure --family ising --qubits 5 --ibm any   # real device, least busy one
```

The second line needs an IBM Quantum account saved with `QiskitRuntimeService.save_account` and uses its
device time. It reads the current calibration first, so the circuit fits the device as it is that day.
This path has been tested with IBM's simulated backends only, not yet on a real device.

**Compare all methods** on one state, with the noise simulated:

```bash
qstateprep compare --family ising --qubits 5 --device sherbrooke
```

**From Python:**

```python
import numpy as np
from qstateprep.devices import get_device
from qstateprep.evaluate import simulate
from qstateprep.prepare import prepare, save_circuit

x = np.linspace(-4, 4, 32)
target = np.exp(-(x**2) / 4) * np.exp(2j * x)  # a moving wave packet
target = target / np.linalg.norm(target)
device = get_device("sherbrooke", 5)

best = prepare(target, device)
print(best.name, best.plan.f_estimated)
print(simulate(best.plan, target, device)["f_noisy"])
save_circuit(best.circuit, "packet.qasm")
```

## Reproduce everything

```bash
qstateprep run                # all experiments, writes results/*.csv
qstateprep figures            # figures, report tables and docs/index.html
cd report && latexmk -pdf report.tex
```

The full run took about 45 minutes with 20 worker processes on a desktop with 28 threads. Each worker uses one
thread, and `--workers` sets how many run at once. Add `--quick` for a small version that finishes in about a
minute and goes to `results-quick/`, away from the published data.

## Methods

| Method | Exact | Knob | CNOTs, all qubits connected |
|---|---|---|---|
| Isometry (Qiskit default) | yes | | 2^n - n - 1 |
| Multiplexed rotations | yes | | 2^(n+1) - 2n - 2 |
| Schmidt (Plesch and Brukner) | yes | | about 23/24 of 2^n for even n |
| Low-rank Schmidt | no | rank | between the last row and Schmidt |
| Matrix product state | no | bond dimension | 2n - 3 for bond 2 |
| Largest amplitudes (Gleinig and Hoefler) | no | number kept, k | grows like k times n |
| Variational layers | no | depth d | (n - 1)(d - 1) |
| CNOT blocks | no | CNOTs, k | k, and no routing on a chain |

The encoders for classical data (basis, angle, IQP, amplitude) are in `encodings.py`.

## Layout

```
src/qstateprep/
  states.py         target states
  methods/          one file per group of methods
  devices.py        chains of qubits cut from IBM calibration snapshots
  evaluate.py       compile, predict, add noise, score
  prepare.py        find the best circuit for a state and save it
  hardware.py       estimate the fidelity from measurements, also on real devices
  experiments.py    the experiments and their settings
  analysis.py       choosing and averaging
  figures.py        figures
  report.py         numbers and tables for the report
  page.py           interactive results page
tests/              run with: pytest -n auto
results/            raw data behind every figure
figures/            figures as PNG and PDF
report/             LaTeX source and PDF
docs/               interactive results page, one HTML file
```

## Limits

- All results are simulations with calibration snapshots. Crosstalk, drift and leakage are missing.
- Every method reads the full list of amplitudes, so none of this scales past what a classical computer
  can store.
- Training has to be repeated for each state. It takes a few seconds per circuit, and up to about a minute
  for a full search at 10 qubits.
- Nothing here has been run on a real device yet.

## The first version

This started as a notebook for a quantum computing course at Ruhr-Universität Bochum. The code here is a
complete rewrite, and [CHANGELOG.md](CHANGELOG.md) lists what was wrong before. The original notebook and report
are kept under the tag
[`V1.0`](https://github.com/Olajide-Badejo/Quantum-State-Preparation-Methods/tree/V1.0).

## Licence

MIT, see [LICENSE](LICENSE).
