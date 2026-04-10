# Quantum State Preparation Methods

Comparative study of quantum state preparation methods, covering:
- Classical-to-quantum encoding methods (basis, angle, pi/4-angle, IQP, amplitude)
- Exact synthesis approaches (Qiskit `StatePreparation`, isometry circuits)
- Approximate approaches (VQSP, truncation)
- Noise-aware benchmarking with calibrated backend assumptions

## Project Contents
- `Olajide_Badejo_Jupyter_qc_project.ipynb`: main notebook (full implementation + experiments)
- `Olajjide_Badejo_PDF_qc_project.pdf`: report export
- `qc_project.tex`: LaTeX source of the report
- `qc_project_*.png`: generated figures used in the report/notebook

## Quick Start (Portable)
1. Create a fresh Python environment (recommended Python 3.10+).
2. Install dependencies:
   ```bash
   pip install jupyter numpy scipy matplotlib pandas qiskit qiskit-aer qiskit-ibm-runtime
   ```
3. Open and run:
   ```bash
   jupyter notebook Olajide_Badejo_Jupyter_qc_project.ipynb
   ```

The notebook kernel metadata is set to `python3` so it can run on different machines without a machine-specific conda kernel name.

## Overview Snapshots
These are key result visuals from the project.

### Benchmark Method Comparison
![Benchmark comparison](qc_project_42_3.png)

### Noise/Method Performance View
![Noise-method view](qc_project_42_5.png)

### Scaling Results
![Scaling panel](qc_project_51_3.png)

### Final Comparative Plot
![Final comparison](qc_project_54_5.png)

## Notes
- If you re-run the notebook end-to-end, figures and CSVs may be regenerated with potentially different random-seed outcomes for variational parts.
- The repository keeps core static report figures (`qc_project_*.png`) for reproducibility and README preview.
