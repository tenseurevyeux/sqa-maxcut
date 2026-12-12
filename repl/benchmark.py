# %%
from pathlib import Path

from maxcut_bench import BenchmarkConfig, WeightedGraph, run_benchmark

# %%
data_root = Path("../data") if Path("../data").exists() else Path("data")
instance = data_root / "instances/very-hard-05.txt"
graph = WeightedGraph.from_edge_list(instance)
print(f"{graph.vertex_count} vertices, {len(graph.edges)} edges")

# %%
config = BenchmarkConfig(
    master_seed=42,
    annealing_steps=50,
    layers=8,
    max_iterations=200,
)
records = run_benchmark(graph, config)

# %%
for record in sorted(records, key=lambda item: item.result.cut_value, reverse=True):
    result = record.result
    print(
        f"{result.algorithm:30} cut={result.cut_value:6.2f} "
        f"time={result.elapsed_seconds:.6f}s seed={record.derived_seed}"
    )

# %%
best = max(records, key=lambda item: item.result.cut_value).result
print(best.assignment)
assert graph.cut_value(best.assignment) == best.cut_value
