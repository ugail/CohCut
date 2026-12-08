# CohCut: Structural Compression of Equivariant Quantum Neural Networks from the Gradient-Mode Kernel

*Ugail H, Howard N (2026) CohCut: Structural compression of equivariant quantum neural networks from the gradient-mode kernel. Under Review

Quantum neural networks can be large, with many parameters and gates that contribute little to a given measured output. **CohCut is an open-source toolkit that decides, before any training, which trainable phases and which two-qubit gates of a U(1)-equivariant brickwork circuit can be removed**, from a classical description of the circuit, the readout, the initialisation prior and, optionally, a noise channel. Its instrument is the gradient-mode kernel, the matrix of gradient correlations averaged over initialisations and over Haar-random inputs. The toolkit separates what can be removed exactly from what can only be removed approximately, and it reports where compression stops being safe.

<img width="2715" height="1833" alt="Figure1" src="https://github.com/user-attachments/assets/ae5c743b-a490-44bc-a775-cc83dafa0408" />


## What does this show?

The headline findings, established in exact simulation of an eight-qubit, four-layer circuit in the single-excitation sector under nine noise channels, are:

1. **Half of the raw phases are redundant by symmetry.** A gauge argument reduces the 32 raw phases to 16 relative phases, one per hopping gate. The reduction is exact for the noiseless circuit and for the seven channels that commute with local Z rotations, where the gauge leakage of the kernel is at machine precision.

2. **The readout's light cone removes six more coordinates, and their gates, exactly.** Of the 16 relative phases, 10 are live and 6 are dead. The six gates carrying dead coordinates can be deleted with no change to the output, and the exactly reduced circuit trains to the same risk as the full circuit, with the ten live coordinates agreeing to 1.2 × 10⁻¹⁴.

3. **A further approximate step to eight coordinates keeps 99.87% of the gradient energy.** Removing the two lowest-capacity live coordinates retains 99.8747% of the population kernel trace. Going to four coordinates retains 73.5% to 91.7%, depending on the rule.

4. **Simulated noise does not change the selection.** Across 80 comparisons, covering 8 channels, 5 noise targets and 2 compression ratios, the equal-weight selection on the exact noisy population kernel is identical to the noiseless one. The weighted rule moves, but its gain stays between −0.004% and +0.020% of the trace.

5. **The compressed circuits match the full circuit on the benchmark.** With twenty-four training inputs and a fixed training budget, the eight-coordinate circuit and the eight-gate circuit have mean noisy population risks within 0.2% of the full circuit (0.044966 and 0.044881 against 0.044944).

6. **Exhaustive controls support the choice, and show its limits.** Among all 45 eight-coordinate subsets of the live coordinates, the selected subset has the least function distortion and ranks fifth by trained risk, within 0.05% of the full circuit. Among all 45 pairs of live-gate deletions, the removed pair is first on the sample-kernel, population-kernel and function-distortion scores. Retained gradient energy tracks function distortion (rank correlation −0.91) far better than it tracks trained risk (−0.21), and removing gates down to four degrades the risk severely on every task.

## Contents

- **`CohCut_paper_notebook.ipynb`** is the full reproduction notebook. It materialises the package modules verbatim from its source cells, runs the self-test battery, builds the kernel, establishes the exact reductions, runs the compression and noise-dependence maps, the gate eviction, the training comparisons, the replication set, the benchmark and the exhaustive controls, and renders Figures 1 to 5 and Tables 1 to 3. It autodetects Google Colab against local execution and runs in three modes, a smoke mode completing in under a minute, a paper mode reproducing the full study, and a figures mode re-rendering every figure and table from cached CSVs. Each phase caches its results, so an interrupted run resumes where it stopped.

- **`verify_results.py`** is a quick verification script for reviewers. It loads the precomputed tables in `Results/` and confirms that every headline number in the paper is reproducible from those tables. It runs in a couple of seconds, needs no GPU, and prints a clean PASS/FAIL summary.

- **`cohcut/`** is the Python package. It contains the circuit model and noise channels (`cohalign_core.py`), the response terms of the gradients (`cohalign_rates.py`), the validation utilities (`cohalign_bench.py`), the gradient-mode kernel, the gauge and light-cone reductions and the compression moves (`cohcut_kernel.py`), and the training protocol (`cohcut_train.py`). The first three modules are shared with [CohAlign](https://github.com/ugail/CohAlign). The module files are byte-identical to `Results/cohcut_src/` and their SHA-256 hashes match the paper-run manifest.

- **`scripts/quick_compress.py`** is a minimal worked example showing how to build the kernel of a small circuit, apply the two exact reductions, compress to half the coordinates and test whether a noise channel changes the selection.

- **`tests/`** is a pytest suite verifying the adjoint channels, the exact gradients against the parameter-shift rule, the gauge counting and gauge invariance, the vanishing gauge leakage of the Z-covariant channels, the exact freedom of gates with dead coordinates, the amplitude-damping law, the bookkeeping of the compression moves and the training parametrisation.

- **`Results/`** is the archived paper run. It holds every CSV, the five figures, the three tables, the machine-readable `headline_numbers.json`, the `paper_run_manifest.json` recording the environment with SHA-256 hashes of the modules, every CSV and every figure, and the exact module sources in `Results/cohcut_src/`. The `.key` files beside the CSVs are cache stamps that let the notebook reuse these results.

- **`requirements.txt`** lists the full dependencies (NumPy, pandas, matplotlib). **`requirements-verify.txt`** lists the minimal dependencies for `verify_results.py` only (NumPy, pandas).

## Quick start

The fastest way to check the headline numbers is:

```
git clone https://github.com/ugail/CohCut.git
cd CohCut
pip install -r requirements-verify.txt
python verify_results.py
```

The script loads the precomputed CSVs in `Results/`, recomputes every quantity claimed in the manuscript, and prints a PASS/FAIL summary. A full pass takes a couple of seconds on any laptop.

To compress a small circuit interactively:

```
pip install -r requirements.txt
python scripts/quick_compress.py
```

## Reproducing the full pipeline

Re-running the full pipeline requires Python 3.10 or later. No GPU is needed; the toolkit is pure NumPy and runs on a standard CPU.

```
jupyter notebook CohCut_paper_notebook.ipynb
```

The notebook autodetects whether it is running in Google Colab, where it mounts Drive and writes to `CohCut/Results` inside "My Drive" (set `COHCUT_DRIVE_DIR` to choose another folder), or locally, where it writes to `./cohcut_outputs`. Set the environment variable `COHCUT_MODE` to `smoke`, `paper` or `figures`. A paper-mode run reproduces the archived `Results/` from an empty output directory, including the run manifest. The archived run took 7.8 hours on a two-core cloud processor, almost all of it in the training phases. To redraw the figures and tables without recomputing, copy the contents of `Results/` into the output folder and run in `figures` mode.

## Tests

```
pip install pytest
pytest tests
```

The structural invariant tests run in a couple of seconds at a small system size and are independent of the precomputed tables.

## What CohCut reports

For a chosen circuit, readout, initialisation prior and optional noise channel, the package provides:

- **`haar_kernel` / `gradient_kernel`**, the gradient-mode kernel with the input average taken exactly over the sector or over a sample of inputs, built from exact adjoint-method gradients.
- **`relative_phase_basis` / `gauge_null_basis` / `gauge_leakage`**, the gauge reduction to one relative phase per hopping gate, with a diagnostic that is zero whenever the reduction is exact for the channel.
- **`effective_dimension`**, the numerical rank and participation ratio of the reduced kernel, whose diagonal separates live from dead coordinates.
- **`greedy_compress` / `topk_direction_matrix`**, the approximate reduction by pruning and tying, under the equal-weight or weighted rule, with the retained trace.
- **`projector_distance`**, the distance between two retained subspaces, used to test whether noise changes the selection.
- **`edge_eviction_map` / `gate_exactly_free` / `evict_edges`**, the distortion caused by deleting each hopping gate and a direct test of whether a gate is exactly free.
- **`make_task` / `Student` / `train_adam` / `population_risk`**, the teacher and student training protocol with the exact Haar-population risk.

## Who is this for?

- **Researchers in quantum machine learning** who want to know, before training, how many parameters and two-qubit gates an equivariant circuit needs for a given readout.
- **Researchers in circuit compression and noise-aware ansatz design** who want a worked, reproducible example that separates exact reductions from approximate ones and tests whether noise should influence the choice.
- **Reviewers** who want to verify every headline number from precomputed tables in a couple of seconds, without re-running the pipeline.

## Citation

If you use this toolkit or the precomputed result tables, please cite:

> Ugail H, Howard N (2026) CohCut: Structural compression of equivariant quantum neural networks from the gradient-mode kernel. Under Review.

## License

Released under the MIT License. See `LICENSE` for the full text.
