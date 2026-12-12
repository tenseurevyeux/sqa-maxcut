"""Run a small reproducible benchmark from the repository root.

Usage:
    uv run python examples/run_benchmark.py
"""

from pathlib import Path

from maxcut_bench import BenchmarkConfig, WeightedGraph, run_benchmark

instance_path = Path("data/instances/easy-01.txt")
graph = WeightedGraph.from_edge_list(instance_path)
records = run_benchmark(
    graph,
    BenchmarkConfig(master_seed=42, annealing_steps=50, layers=8),
)

for record in sorted(records, key=lambda item: item.result.cut_value, reverse=True):
    result = record.result
    print(
        f"{result.algorithm:30} cut={result.cut_value:6.1f} "
        f"time={result.elapsed_seconds:.6f}s"
    )
