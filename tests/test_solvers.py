from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from maxcut_bench import (
    BenchmarkConfig,
    WeightedGraph,
    greedy_local_search,
    projected_gradient_ascent,
    random_assignment,
    run_benchmark,
    simulated_quantum_annealing,
)


@pytest.fixture
def graph() -> WeightedGraph:
    return WeightedGraph(
        vertex_count=4,
        edges=np.array([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]),
        weights=np.array([3.0, 5.0, 2.0, 4.0, 6.0]),
    )


@pytest.mark.parametrize(
    "solver",
    [
        lambda graph: random_assignment(graph, seed=7),
        lambda graph: greedy_local_search(graph, seed=7),
        lambda graph: projected_gradient_ascent(
            graph, seed=7, learning_rate=0.1, max_iterations=20
        ),
        lambda graph: simulated_quantum_annealing(
            graph,
            seed=7,
            annealing_steps=8,
            layers=3,
        ),
    ],
)
def test_solvers_return_valid_scored_assignments(graph: WeightedGraph, solver) -> None:
    result = solver(graph)

    assert result.assignment.shape == (graph.vertex_count,)
    assert set(result.assignment.tolist()) <= {-1, 1}
    assert result.cut_value == graph.cut_value(result.assignment)
    assert result.elapsed_seconds >= 0.0


def test_greedy_result_has_no_strictly_improving_flip(graph: WeightedGraph) -> None:
    result = greedy_local_search(graph, seed=11)

    for vertex in range(graph.vertex_count):
        flipped = result.assignment.copy()
        flipped[vertex] *= -1
        assert graph.cut_value(flipped) <= result.cut_value


def test_benchmark_derives_reproducible_distinct_solver_seeds(
    graph: WeightedGraph,
) -> None:
    config = BenchmarkConfig(
        master_seed=23, annealing_steps=8, layers=3, max_iterations=20
    )
    first = run_benchmark(graph, config)
    second = run_benchmark(graph, config)

    assert [record.derived_seed for record in first] == [
        record.derived_seed for record in second
    ]
    assert len({record.derived_seed for record in first}) == 4
    assert [record.result.cut_value for record in first] == [
        record.result.cut_value for record in second
    ]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"annealing_steps": 1}, "annealing_steps"),
        ({"layers": 1}, "layers"),
        ({"initial_field": 0.0}, "fields"),
        ({"final_field": 0.0}, "fields"),
    ],
)
def test_sqa_rejects_invalid_parameters(
    graph: WeightedGraph, kwargs: dict[str, float | int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        simulated_quantum_annealing(graph, seed=1, **cast(Any, kwargs))
