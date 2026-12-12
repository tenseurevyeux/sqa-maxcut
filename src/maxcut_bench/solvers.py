"""Heuristic solvers for weighted Max-Cut."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from maxcut_bench.graph import SpinAssignment, WeightedGraph


@dataclass(frozen=True, slots=True)
class SolverResult:
    """The result of one deterministic solver run."""

    algorithm: str
    assignment: SpinAssignment
    cut_value: float
    elapsed_seconds: float
    iterations: int
    seed: int | None
    metadata: dict[str, Any] = field(default_factory=dict)


def _result(
    graph: WeightedGraph,
    algorithm: str,
    assignment: NDArray[np.integer],
    started_at: float,
    iterations: int,
    seed: int | None,
    **metadata: Any,
) -> SolverResult:
    spins = graph.validate_assignment(assignment)
    return SolverResult(
        algorithm=algorithm,
        assignment=spins,
        cut_value=graph.cut_value(spins),
        elapsed_seconds=perf_counter() - started_at,
        iterations=iterations,
        seed=seed,
        metadata=metadata,
    )


def random_assignment(graph: WeightedGraph, *, seed: int | None) -> SolverResult:
    """Create a random spin assignment as a reproducible baseline."""
    started_at = perf_counter()
    rng = np.random.default_rng(seed)
    assignment = rng.choice(np.array([-1, 1], dtype=np.int8), size=graph.vertex_count)
    return _result(graph, "random", assignment, started_at, 1, seed)


def greedy_local_search(
    graph: WeightedGraph,
    *,
    seed: int | None,
    max_passes: int = 1_000,
) -> SolverResult:
    """Improve a random assignment by accepting strictly beneficial vertex flips."""
    if max_passes <= 0:
        raise ValueError("max_passes must be positive")
    started_at = perf_counter()
    rng = np.random.default_rng(seed)
    assignment = rng.choice(np.array([-1, 1], dtype=np.int8), size=graph.vertex_count)
    passes = 0
    for _ in range(max_passes):
        passes += 1
        improved = False
        for vertex in range(graph.vertex_count):
            gain = assignment[vertex] * float(graph.matrix[vertex] @ assignment)
            if gain > 0.0:
                assignment[vertex] *= -1
                improved = True
        if not improved:
            break
    return _result(
        graph,
        "greedy-local-search",
        assignment,
        started_at,
        passes,
        seed,
        max_passes=max_passes,
    )


def projected_gradient_ascent(
    graph: WeightedGraph,
    *,
    seed: int | None,
    learning_rate: float = 0.1,
    max_iterations: int = 1_000,
) -> SolverResult:
    """Optimize a box relaxation and retain the best rounded assignment found.

    The relaxed objective is ``sum(w_ij * (1 - x_i * x_j) / 2)`` over
    ``x in [-1, 1]^n``. Its gradient is ``-0.5 * W @ x`` for the symmetric
    adjacency matrix ``W`` used by :class:`WeightedGraph`.
    """
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    started_at = perf_counter()
    rng = np.random.default_rng(seed)
    relaxed = rng.uniform(-1.0, 1.0, size=graph.vertex_count)
    best_assignment = np.where(relaxed >= 0.0, 1, -1).astype(np.int8)
    best_value = graph.cut_value(best_assignment)

    for _iteration in range(1, max_iterations + 1):
        gradient = -0.5 * graph.matrix @ relaxed
        relaxed = np.clip(relaxed + learning_rate * gradient, -1.0, 1.0)
        assignment = np.where(relaxed >= 0.0, 1, -1).astype(np.int8)
        value = graph.cut_value(assignment)
        if value > best_value:
            best_assignment, best_value = assignment, value
    return _result(
        graph,
        "projected-gradient-ascent",
        best_assignment,
        started_at,
        max_iterations,
        seed,
        learning_rate=learning_rate,
    )


def simulated_quantum_annealing(
    graph: WeightedGraph,
    *,
    seed: int | None,
    beta: float = 0.95,
    initial_field: float = 2.0,
    final_field: float = 0.01,
    annealing_steps: int = 100,
    layers: int = 10,
) -> SolverResult:
    """Run a Suzuki-Trotter simulated quantum annealing heuristic.

    The classical Ising energy is ``sum(w_ij * s_i * s_j)``; minimizing it
    maximizes the cut up to an additive constant. The transverse field follows
    a strictly positive linear schedule to avoid the singular ``tanh(0)`` term.
    """
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(initial_field) or not np.isfinite(final_field):
        raise ValueError("fields must be finite")
    if initial_field <= 0.0 or final_field <= 0.0:
        raise ValueError("fields must be positive")
    if annealing_steps < 2:
        raise ValueError("annealing_steps must be at least 2")
    if layers < 2:
        raise ValueError("layers must be at least 2")

    started_at = perf_counter()
    rng = np.random.default_rng(seed)
    states = rng.choice(
        np.array([-1, 1], dtype=np.int8), size=(layers, graph.vertex_count)
    )
    local_fields = states @ graph.matrix.T
    fields = np.linspace(initial_field, final_field, annealing_steps)

    for transverse_field in fields:
        coupling = 0.5 * np.log(1.0 / np.tanh(beta * transverse_field / layers))
        for layer in range(layers):
            previous_layer = (layer - 1) % layers
            next_layer = (layer + 1) % layers
            for vertex in range(graph.vertex_count):
                spin = int(states[layer, vertex])
                classical_delta = -2.0 * spin * local_fields[layer, vertex] / layers
                quantum_delta = (
                    2.0
                    * coupling
                    * spin
                    * (states[previous_layer, vertex] + states[next_layer, vertex])
                )
                delta_energy = classical_delta + quantum_delta
                if delta_energy <= 0.0 or rng.random() < np.exp(-beta * delta_energy):
                    new_spin = -spin
                    states[layer, vertex] = new_spin
                    local_fields[layer] += (new_spin - spin) * graph.matrix[:, vertex]

    assignment = np.where(states.mean(axis=0) >= 0.0, 1, -1).astype(np.int8)
    return _result(
        graph,
        "simulated-quantum-annealing",
        assignment,
        started_at,
        annealing_steps * layers * graph.vertex_count,
        seed,
        beta=beta,
        initial_field=initial_field,
        final_field=final_field,
        annealing_steps=annealing_steps,
        layers=layers,
    )
