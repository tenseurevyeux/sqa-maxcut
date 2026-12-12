# MaxCut Bench

A clean, reproducible Python project for comparing weighted Max-Cut heuristics:
random assignment, greedy local search, projected gradient ascent, and simulated
quantum annealing (SQA).

## Highlights

- **`uv` first:** dependencies, environments, commands, and the lockfile are managed by `uv`.
- **Reliable results:** strict input validation, immutable graph data, raw-unit scoring, and deterministic random streams.
- **Maintainable design:** installable `src/` package, focused modules, a CLI, tests, examples, and English documentation.

## Quick start

Install the project and development tools:

```bash
uv sync
```

Run all tests and static checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Benchmark a provided instance:

```bash
uv run maxcut-bench data/instances/easy-01.txt --seed 42 --steps 50 --layers 8
```

Write results to a CSV file (ignored by Git):

```bash
uv run maxcut-bench data/instances/medium-03.txt --csv results/medium-03.csv
```

## Python API

```python
from pathlib import Path

from maxcut_bench import BenchmarkConfig, WeightedGraph, run_benchmark

graph = WeightedGraph.from_edge_list(Path("data/instances/easy-01.txt"))
config = BenchmarkConfig(master_seed=42, annealing_steps=50, layers=8)
records = run_benchmark(graph, config)

for record in records:
    print(record.result.algorithm, record.result.cut_value)
```

## Edge-list format

Every instance is a UTF-8 file with a two-value header and one-indexed,
undirected weighted edges:

```text
5 6
1 2 3.0
1 3 5.0
2 3 2.0
2 4 4.0
3 4 6.0
4 5 1.0
```

The parser rejects bad counts, duplicate edges, self-loops, invalid vertices,
and non-finite weights. Weights may be negative, although the usual
affirmative-weight approximation guarantees then do not apply.

## Repository layout

```text
.
├── data/instances/       # Curated weighted Max-Cut inputs
├── docs/                 # Methodology
├── examples/             # Executable usage examples
├── repl/                 # Zed REPL scripts using the package
├── src/maxcut_bench/     # Library and command-line interface
├── tests/                # Regression and behavior tests
├── pyproject.toml        # Package, uv, test, and lint configuration
└── uv.lock               # Resolved dependency versions after uv sync
```

## Documentation

- [Methodology](docs/methodology.md): objective definition, algorithms, input contract, and reproducibility policy.
