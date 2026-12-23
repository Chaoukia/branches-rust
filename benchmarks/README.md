# Benchmarks

Tools used to validate and measure the implementations against each other: the memory-efficient Python implementation
against the original one, and the Rust implementation against the Python one (branch `main`). Run them from the root
of the repository; their outputs go to `benchmarks/output/` (ignored by git), unless `BENCH_OUT` says otherwise.

These tools measure the classic search of Branches (branch `classic-branches`), with which all the results in the
README and in `results/` were obtained. On this branch, the search with the binary encodings is hybrid Branches (README,
"Hybrid search"): it has no batch search and does not explore the same search graph as the Python implementation, so
`identity.py`, `validate.sh` and the batch scripts apply to the ordinal encoding only, or to the branch `classic-branches`.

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
