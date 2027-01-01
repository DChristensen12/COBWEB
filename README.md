<h1 align="center">
  <img src="assets/COBWEB_Logo_Transparent.png" width="450" alt="COBWEB">
</h1>

<p align="center">
  <b>C</b>hoosing <b>O</b>ccupations: <b>B</b>enchmarking <b>W</b>ith <b>E</b>lectrons and <b>B</b>osons
</p>

<p align="center">
  <a href="https://github.com/DChristensen12/COBWEB/actions/workflows/tests.yml"><img src="https://github.com/DChristensen12/COBWEB/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <a href="https://www.ibm.com/quantum/qiskit"><img src="https://img.shields.io/badge/Qiskit-6929C4?logo=qiskit&logoColor=white" alt="Qiskit"></a>
  <a href="https://github.com/Qiskit/qiskit-aer"><img src="https://img.shields.io/badge/Qiskit_Aer-6929C4?logo=qiskit&logoColor=white" alt="Qiskit Aer"></a>
  <a href="https://pyscf.org/"><img src="https://img.shields.io/badge/PySCF-2E7D9A" alt="PySCF"></a>
  <a href="https://github.com/qiskit-community/ffsim"><img src="https://img.shields.io/badge/ffsim-4C8C5A" alt="ffsim"></a>
</p>

COBWEB is a selected configuration interaction (CI) code for measuring how accurate selected CI is when its configurations are sampled from a quantum computer. It compares two methods for selecting which configurations to keep, second-order perturbation theory and sampling from a prepared quantum state, at the same subspace sizes, on both electronic (fermionic) and vibrational (bosonic) Hamiltonians. One selection engine runs on both, so a comparison made on electrons can be repeated on molecular vibrations without changing any code. Every system we chose is small enough to diagonalize exactly, so every error is measured against the exact answer.

## What it can do

The pipeline runs from a geometry or a model system to a scored comparison. Each step is one script that saves its result to `results/`, and the Makefile chains them.

| What it does | Script | Command |
|---|---|---|
| Builds the two model systems, a Hubbard chain and three coupled Morse modes | `src/hamiltonians.py` | `make hamiltonians` |
| Builds the full CI Hamiltonian of a small molecule from PySCF integrals, one row per determinant | `src/molecules.py` | `make molecules` |
| Computes a quartic force field at B3LYP/6-31+G(d,p), builds the vibrational CI (VCI) Hamiltonian, and prints its fundamentals next to measured values | `src/vibrations.py` | `make vibrations` |
| Builds a local unitary cluster Jastrow (LUCJ) circuit with coupled cluster singles and doubles (CCSD) parameters, for a square or heavy-hex qubit layout, and saves the state it prepares | `src/circuits.py` | `make circuits`, `make circuits-heavy-hex` |
| Runs the heavy-hex circuit in Qiskit Aer with FakeKingston, a stored snapshot of the error rates of IBM's ibm_kingston processor that ships with qiskit-ibm-runtime, or submits it to IBM quantum hardware | `src/hardware.py` | `make hardware-fake` |
| Runs the heavy-hex circuits in Qiskit Aer with FakeKingston's error rates scaled by a common factor | `src/noise_sweep.py` | `python src/noise_sweep.py` |
| Scores perturbation theory, sampling from the exact state and every circuit run by their energy error at the same subspace sizes, for the ground state and, on vibrations, the fundamentals | `src/compare.py` | `make compare-real` |

The selection engine is `src/utils.py`. Its only inputs are a matrix and a label for each row, so it runs unchanged on determinants and on vibrational states. It grows a subspace by Epstein-Nesbet perturbation scores, for one state or several at once, samples configurations from any state vector, and returns the subspace energy or fundamentals for any set of rows.

## Systems

The comparison currently covers two model systems and eight molecular ones. New molecules go in `MOLECULES` in `src/molecules.py`, and new vibrational systems in `VIBRATIONS` and `MAX_QUANTA` in `src/vibrations.py`. A torsion that the quartic force field cannot describe goes in `LEFT_OUT`, which keeps it out of the VCI.

Acetic acid and chloroacetic acid are two versions of the molecule in our logo, R-CH2-COOH, with R = H and R = Cl. In both, the torsion of the CH2R group is left out, so 17 of the 18 modes go into the VCI.

| System | Side | Built from | Configurations |
|---|---|---|---|
| Hubbard chain | electrons (model) | 6 sites, 3 + 3 electrons, U = 8 t | 400 |
| Morse modes | vibrations (model) | 3 modes on a grid, 8 levels each | 512 |
| stretched H4 | electrons | PySCF, 6-31G, atoms 1.5 angstrom apart | 784 |
| LiH | electrons | PySCF, STO-3G | 225 |
| water | electrons | PySCF, STO-3G | 441 |
| stretched H6 | electrons | PySCF, STO-3G, atoms 1.5 angstrom apart | 400 |
| water | vibrations | quartic force field, 3 modes, up to 6 quanta | 84 |
| formic acid | vibrations | quartic force field, 9 modes, up to 4 quanta | 715 |
| acetic acid | vibrations | quartic force field, 17 modes, up to 4 quanta | 5985 |
| chloroacetic acid | vibrations | quartic force field, 17 modes, up to 4 quanta | 5985 |

## Getting started

```bash
git clone https://github.com/DChristensen12/COBWEB.git
cd COBWEB
pip install -r requirements.txt
make compare-real
python src/noise_sweep.py
make test
```

We run it on Python 3.12. `results/` is not tracked, so on a fresh clone these commands build every result. The first `make compare-real` takes the longest, mostly for acetic and chloroacetic acid. On 6 CPU cores, each of their force fields took about 2 hours and each of their comparisons about 5.5 hours, because perturbation theory grows the subspace all the way to 5985 configurations. After that, each script reuses saved results unless you pass `--overwrite`. Results are saved as `.npz` files in `results/`, and figures as SVG in `figures/`. `make test` runs 45 tests, including each molecule's matrix against PySCF's own full CI solver.

The engine runs on any saved Hamiltonian. From `src/`, this grows a subspace for stretched H6 by perturbation theory and prints its error against full CI, in hartree:

```python
import numpy as np
from utils import epstein_nesbet_order, reference_config, subspace_energy

data = np.load("../results/hamiltonians/h6.npz")
H, E = data["H"], data["E"]
order = epstein_nesbet_order(H, [reference_config(H)], 123)
print(subspace_energy(H, order) - E[0])  # about 0.00156, with 123 of 400 configurations
```

### Running on IBM hardware

Every noisy run so far is a Qiskit Aer simulation. To run on a real IBM chip, save an IBM Quantum account for `qiskit-ibm-runtime`, then run `python src/hardware.py -m lih -b ibm_kingston --submit --overwrite`. Nothing is sent without `--submit`. Passing `--job-id` with the same `-m` and `-b` collects a job that has already finished.

### Orbital signs and threads

PySCF's multithreaded Hartree-Fock can return orbitals with different signs from one run to the next. If `src/circuits.py` fails with `energies differ`, rerun `src/molecules.py` and `src/circuits.py` for that molecule with `OMP_NUM_THREADS=1` and `--overwrite`.

## Tutorials

Each tutorial covers one stage of the project, in the order it was built, and builds on the ones before it. Tutorials 2 to 7 also run on Colab, where the first cell downloads the code.

| | Notebooks | What it covers |
|---|---|---|
| 1 | [Where vibrational frequencies come from](notebooks/Tutorial_1-Background/01_vibrational_frequencies.ipynb), [Picking the configurations that matter](notebooks/Tutorial_1-Background/02_choosing_configurations.ipynb) | Why vibrations need more than the harmonic approximation, and why selected CI keeps only a subset |
| 2 | [Building the matrices](notebooks/Tutorial_2-Selection_Engine/01_building_the_matrices.ipynb), [Choosing configurations](notebooks/Tutorial_2-Selection_Engine/02_choosing_configurations.ipynb), [Hands-on](notebooks/Tutorial_2-Selection_Engine/03_hands_on.ipynb) | The model systems and the selection engine |
| 3 | [The electronic front end](notebooks/Tutorial_3-Electronic_Frontend/03_electronic_frontend.ipynb) | Molecular Hamiltonians from PySCF |
| 4 | [Sampling a real circuit](notebooks/Tutorial_4-Circuit_Sampler/04_sampling_a_real_circuit.ipynb) | LUCJ circuits and circuit sampling |
| 5 | [The vibrational front end](notebooks/Tutorial_5-Vibrational_Frontend/05_vibrational_frontend.ipynb) | Quartic force fields and VCI |
| 6 | [Comparing on real molecules](notebooks/Tutorial_6-Real_Molecules_Comparison/06_real_molecules_comparison.ipynb) | The comparison on every molecule, heavy-hex circuits and a first noisy run |
| 7 | [Final analyses](notebooks/Tutorial_7-Final_Analyses/07_final_analyses.ipynb) | The noise sweep, when sampling is more accurate, and the numbers we report |

## Where it stands

We ran the comparison on every system above. LUCJ circuit sampling never gave a smaller energy error than perturbation theory on any of the four molecules. On formic acid, sampling from the exact state gave a smaller error at 2 of 18 sizes on the fundamentals and at none of 18 on the zero-point energy. On acetic acid it gave a smaller error at none of 14 sizes on the fundamentals and at 1 of 19 on the zero-point energy, and on chloroacetic acid at none of 15 and at 2 of 19. The Morse modes were the only system on which sampling was more accurate at most sizes (11 of 15). No circuit has been run on quantum hardware yet. Tutorial 7 has the full analysis for every system except the two logo acids, and lists the next steps: optimized circuit parameters, configuration recovery, a run on ibm_kingston, a circuit for vibrations and larger systems.

## Paper and poster

The [paper](documents/COBWEB_paper.pdf) has the full methods and results, and the [poster](documents/QCC_Poster.pdf) gives a one-page summary.

<a href="documents/QCC_Poster.pdf">
  <img src="assets/QCC_Poster.png" width="100%" alt="COBWEB poster" />
</a>


# Thank you to all of those who contributed!

<a href="https://github.com/DChristensen12/COBWEB/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=DChristensen12/COBWEB&max=100&columns=10&anon=1&v=2" width="34%" alt="Contributors" />
</a>

COBWEB is a project of Quantum Computing at Berkeley (QC@B). Thank you to the Challenge Institute for Quantum Computation (CIQC) and the Associated Students of the University of California (ASUC) for sponsoring us!

And a special thank you to our advisor, Wendy Billings, for all of her mentorship and kindness!
