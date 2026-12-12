"""Benchmark orchestration with deterministic per-solver random streams."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from maxcut_bench.graph import WeightedGraph
from maxcut_bench.solvers import (
    SolverResult,
    greedy_local_search,
    projected_gradient_ascent,
    random_assignment,
    simulated_quantum_annealing,
)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Parameters shared by a complete benchmark run."""

    master_seed: int = 1_984
    learning_rate: float = 0.1
    max_iterations: int = 1_000
    max_passes: int = 1_000
    beta: float = 0.95
    initial_field: float = 2.0
    final_field: float = 0.01
    annealing_steps: int = 100
    layers: int = 10


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    """One solver result together with its deterministic derived seed."""

    result: SolverResult
    derived_seed: int


def run_benchmark(
    graph: WeightedGraph, config: BenchmarkConfig = BenchmarkConfig()
) -> list[BenchmarkRecord]:
    """Run all algorithms using independently derived reproducible seeds."""
    seed_sequences = np.random.SeedSequence(config.master_seed).spawn(4)
    seeds = [
        int(sequence.generate_state(1, dtype=np.uint64)[0])
        for sequence in seed_sequences
    ]
    results = [
        random_assignment(graph, seed=seeds[0]),
        greedy_local_search(graph, seed=seeds[1], max_passes=config.max_passes),
        projected_gradient_ascent(
            graph,
            seed=seeds[2],
            learning_rate=config.learning_rate,
            max_iterations=config.max_iterations,
        ),
        simulated_quantum_annealing(
            graph,
            seed=seeds[3],
            beta=config.beta,
            initial_field=config.initial_field,
            final_field=config.final_field,
            annealing_steps=config.annealing_steps,
            layers=config.layers,
        ),
    ]
    return [
        BenchmarkRecord(result=result, derived_seed=seed)
        for result, seed in zip(results, seeds, strict=True)
    ]
