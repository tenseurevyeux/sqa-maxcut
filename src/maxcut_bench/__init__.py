"""Public package interface for MaxCut Bench."""

from maxcut_bench.benchmark import BenchmarkConfig, BenchmarkRecord, run_benchmark
from maxcut_bench.graph import WeightedGraph
from maxcut_bench.solvers import (
    SolverResult,
    greedy_local_search,
    projected_gradient_ascent,
    random_assignment,
    simulated_quantum_annealing,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkRecord",
    "SolverResult",
    "WeightedGraph",
    "greedy_local_search",
    "projected_gradient_ascent",
    "random_assignment",
    "run_benchmark",
    "simulated_quantum_annealing",
]
