# Benchmarks

Tools used to validate and measure the implementations against each other: the memory-efficient Python implementation
against the original one, and the Rust implementation against the Python one (branch `main`). Run them from the root
of the repository; their outputs go to `benchmarks/output/` (ignored by git), unless `BENCH_OUT` says otherwise.

| Script | Purpose |
|---|---|
| `compare_full.py` | Runs every experiment of `src/experiments.py` (300 s time limit) with the original implementation (extracted from git at `--original_ref`) and the current one (`--labels` names the two versions; `--skip_original` runs the current one only, `--batch` and `--threads` select the batch search), each in its own process, recording the solution, the runtime and the peak memory (physical footprint, sampled every second, and the process' own peak RSS). With `--graceful`, a run reaching the memory limit is stopped as at the time limit and reports the best tree found so far (otherwise it is killed). Shows a progress bar. |
| `run_experiment.py` | Runs one experiment for `compare_full.py`; `--memory_limit_gb` stops the search at a memory limit, between two iterations, and reports the best tree found so far. |
| `comparison_csv.py`, `comparison_table.py` | Build a results CSV (e.g. `results/rust_comparison.csv`) from the output of `compare_full.py` (records of a rerun replace those of the same runs), and Markdown tables from it. |
| `report_full.py` | Text report of `compare_full.py`: validity (same solutions when both complete), runtime and memory ratios. |
| `stepwise.py`, `stepwise_table.py` | Runtime of `solve()` after each step of the memory-efficiency work (one commit per step) on the heaviest experiments, with a progress bar; table of memory and runtime per step for the main README. |
| `validate.sh` | Validates a change against the original implementation and a baseline commit: identity of the whole final search graph on 32 experiments in both bit vector modes, memory on the heaviest experiments, runtime on mid-sized and large runs. macOS (zsh). |
| `summarize.py` | Summary of a `validate.sh` run. |
| `identity.py` | Fingerprint of the result and of every node of the final search graph, for a given source directory (Python or Rust implementation). |
| `summary_table.py` | Summary table of the main README: Python implementation, serial and parallel Rust searches (`results/summary_comparison.csv`). |
| `batch_sweep.py`, `batch_report.py`, `batch_compare.py` | Batch search (`solve(batch=k, threads=t)`): sweep of the batch size on the experiments with the Rust command-line runner (peak memory with `/usr/bin/time -l`), with a progress bar; report of its validity (same objective as the serial search), work (expansions), rounds and estimated parallel speedup; comparison with the serial search on the full experiments (tables of the main README, `results/batch_comparison.csv`). |
| `literati_compare.py`, `literati_run.py`, `branches_run.py`, `literati_data.py`, `literati_table.py` | Comparison with Literati (Upadhya and Cohen, NeurIPS 2026, https://arxiv.org/abs/2609.09299), on the datasets of `src/experiments.py` (`--suite ours`: Literati on the one-hot data, Branches with binary and with multiway splits) and on the 24 datasets of the Literati paper (`--suite literati`, exported by `literati_data.py`: numerical features for Literati, binarised with 16 quantiles per feature for Branches as the paper did, and the adaptive search below), over a grid of depth limits and penalties. Every run in its own process with a time limit and a memory limit (the best tree found so far is reported), peak memory sampled every second, progress bar and ETA; tables with one group of columns per method (objective, accuracy, splits, time, memory), `results/literati_comparison.csv`. |
| `fronts_report.py` | Accuracy/complexity fronts of the comparison with Literati, from `literati_compare.py` run over a grid of lambdas: one figure per dataset with a row per depth (front of training accuracy against leaves, runtime per lambda, peak memory per lambda; filled markers for proven optima, hollow for runs stopped at a limit), the same figures for Branches with binary splits against Literati only (`binary_vs_literati/`, with an overview of the fronts), and a report (time to produce each front, proofs, memory; every lambda). Multiway trees count the leaves of their compact form (`plot_tree(compact=True)`), recorded by `branches_run.py`. `results/fronts_ours.csv`, `results/fronts_literati.csv`. |
| `adaptive/` | Standalone experiment (a Rust crate using `rust/` as a library, which it does not modify): the serial search of Branches with Literati's adaptive discretization of numerical features, the 16 thresholds of a CART tree fitted on the examples of each branch, the branches identified by their examples and depth. Exact over that search space, which is Literati's, not over all trees. A second discretizer takes the 16 quantiles of every feature over the examples of each branch (`quantile`). `cargo build --release --manifest-path benchmarks/adaptive/Cargo.toml`; methods `branches-adaptive` and `branches-quantile` of `literati_compare.py --suite literati`. |
| `memory.py`, `runtime.py`, `runtime_teardown.py` | Memory of the search graph and peak RSS; best-of-k runtime of `solve()`; runtime of `solve()` and of the teardown of the search graph. |

`stepwise.py`, `memory.py` and `validate.sh` measure the steps of the memory-efficiency work on the Python
implementation: run them on Python sources (e.g. extracted from branch `main`).

The Rust implementation was validated and compared with the Python one (branch `main`) as follows:
```
mkdir -p benchmarks/output/sources/main && for f in $(git ls-tree --name-only main src/ | grep '\.py$'); do git show main:$f > benchmarks/output/sources/main/$(basename $f); done
cd benchmarks
SPECS=(monk1-o monk1 monk1-l monk1-f monk2-o monk2 monk2-f monk3-o monk3 monk3-f tictactoe-o tictactoe-f careval-o careval-f nursery-o nursery-f mushroom-o zoo-o zoo zoo-f lymph-o balance-o balance-f careval nursery tictactoe:150000 mushroom:15000 mushroom-f:15000 krvskp:20000 lymph:30000 lymph-f:30000 balance:200000)
uv run python identity.py --src output/sources/main --mode none $SPECS > output/id_python.jsonl
uv run python identity.py --src ../src $SPECS > output/id_rust.jsonl
diff output/id_python.jsonl output/id_rust.jsonl && echo identical
cd ..
uv run python benchmarks/compare_full.py --out benchmarks/output/full_rust.jsonl --limit_gb 18 --graceful --original_ref main --labels python,rust
uv run python benchmarks/report_full.py benchmarks/output/full_rust.jsonl
```
The batch search was validated and compared with the serial search as follows (`identity.py --batch 1` must match the
serial search; `batch_sweep.py` with one thread simulates the parallel search exactly, which the runs with threads must
reproduce):
```
cd benchmarks && uv run python identity.py --src ../src --batch 1 $SPECS > output/id_rust_batch1.jsonl && diff output/id_python.jsonl output/id_rust_batch1.jsonl && cd ..
uv run python benchmarks/batch_sweep.py --out benchmarks/output/batch_sweep.jsonl                  # 1 thread, batch 0 to 256
uv run python benchmarks/batch_report.py benchmarks/output/batch_sweep.jsonl
uv run python benchmarks/batch_sweep.py --out benchmarks/output/batch_full.jsonl --batches 0 4 16 -1 --threads 4 --all --memory_limit_gb 18
uv run python benchmarks/batch_compare.py benchmarks/output/batch_full.jsonl --markdown --csv results/batch_comparison.csv
```

The summary table of the main README (Python implementation, serial and parallel Rust searches, all in the same
harness) reuses the Python runs of `results/rust_comparison.csv` and reruns the Rust searches:
```
uv run python benchmarks/compare_full.py --out benchmarks/output/summary.jsonl --limit_gb 18 --graceful --skip_original --labels python,rust
uv run python benchmarks/compare_full.py --out benchmarks/output/summary.jsonl --limit_gb 18 --graceful --skip_original --labels python,rust-all-tips --batch -1 --threads 4
uv run python benchmarks/summary_table.py benchmarks/output/summary.jsonl
```

The comparison with Literati needs the implementation of its paper, built in its own virtualenv (a Rust toolchain is
required; the clone is patched so that Literati's memory guard, which reads `/proc/self/status`, also works on macOS,
by reading the physical footprint of the process as `rust/src/memory.rs` does):
```
git clone --depth 1 https://github.com/upadhyan/literati.git benchmarks/output/literati
# Patch src/engine.rs: a macOS read_rss_bytes() (see the comment "Benchmark patch" in the clone used for the results).
uv venv --python 3.12 benchmarks/output/literati-venv
uv pip install --python benchmarks/output/literati-venv/bin/python ./benchmarks/output/literati
```
Then, in a tmux session (the runs of `results/literati_comparison.csv`: 32 minutes; the full grid of 4 depths, 4 lambdas and
5 methods would take about a day):
```
uv run python benchmarks/literati_compare.py --out benchmarks/output/literati_compare.jsonl --limit_gb 18 --time_limit 120 --lambdas 0.001 0.005 0.01 --depths 4 6 --methods branches-binary branches-multiway literati
uv run python benchmarks/literati_table.py benchmarks/output/literati_compare.jsonl --csv results/literati_comparison.csv
```
On the datasets of the Literati paper (`results/literati_suite.csv`, about two hours):
```
benchmarks/output/literati-venv/bin/python benchmarks/literati_data.py      # Downloads and exports the 24 datasets.
cargo build --release --manifest-path benchmarks/adaptive/Cargo.toml
uv run python benchmarks/literati_compare.py --suite literati --out benchmarks/output/literati_suite.jsonl --limit_gb 18 --time_limit 60 --lambdas 0.005 --depths 4 6 --methods branches-binary literati branches-adaptive
uv run python benchmarks/literati_compare.py --suite literati --out benchmarks/output/literati_suite.jsonl --limit_gb 18 --time_limit 60 --lambdas 0.005 --depths 4 --methods literati-prequant branches-quantile --resume
uv run python benchmarks/literati_table.py benchmarks/output/literati_suite.jsonl --csv results/literati_suite.csv
```

The accuracy/complexity fronts (lambda swept at every depth; 60 s and 18 GB per run; about 1 h and 2.5 h on an Apple M4 Pro):
```
uv run python benchmarks/literati_compare.py --out benchmarks/output/fronts_ours.jsonl --limit_gb 18 --time_limit 60 --methods branches-binary branches-multiway literati --depths 4 5 6 --lambdas 0.0005 0.001 0.002 0.005 0.01 0.02 0.05
uv run python benchmarks/literati_compare.py --suite literati --out benchmarks/output/fronts_literati.jsonl --limit_gb 18 --time_limit 60 --methods branches-binary branches-adaptive literati --depths 4 6 --lambdas 0.0005 0.002 0.005 0.02 0.05 --names bank raisin wilt segment fault page room bean magic pendigits adult electricity
uv run --with matplotlib python benchmarks/fronts_report.py benchmarks/output/fronts_ours.jsonl --out benchmarks/output/fronts_ours --csv results/fronts_ours.csv
uv run --with matplotlib python benchmarks/fronts_report.py benchmarks/output/fronts_literati.jsonl --out benchmarks/output/fronts_literati --csv results/fronts_literati.csv
```
Literati runs with 4 threads, Branches with binary and multiway splits with the batch search on 4 threads, and the
adaptive search of `adaptive/` on one thread.

The Rust search can also be run without Python, with the command-line runner of `rust/` (one JSON line per run):
```
cargo run --release --manifest-path rust/Cargo.toml -- data/preprocessed/nursery.txt multi 0.01
```

Examples:
```
uv run python benchmarks/compare_full.py --out benchmarks/output/full_compare.jsonl
uv run python benchmarks/report_full.py benchmarks/output/full_compare.jsonl
uv run python benchmarks/comparison_csv.py benchmarks/output/full_compare.jsonl && uv run python benchmarks/comparison_table.py
uv run python benchmarks/stepwise.py --out benchmarks/output/stepwise.jsonl && uv run python benchmarks/stepwise_table.py benchmarks/output/stepwise.jsonl
benchmarks/validate.sh my-change HEAD && uv run python benchmarks/summarize.py my-change
```
The memory readings of `compare_full.py` and `run_experiment.py` (physical footprint) use macOS' `proc_pid_rusage`.
