from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from maxcut_bench import WeightedGraph


def make_graph() -> WeightedGraph:
    return WeightedGraph(
        vertex_count=3,
        edges=np.array([[0, 1], [0, 2], [1, 2]]),
        weights=np.array([1.0, 2.0, 3.0]),
    )


def test_cut_value_matches_exhaustive_optimum() -> None:
    graph = make_graph()
    values = [
        graph.cut_value(np.array(spins, dtype=np.int8))
        for spins in product((-1, 1), repeat=3)
    ]

    assert max(values) == 5.0
    assert graph.cut_value(np.array([1, -1, -1], dtype=np.int8)) == 3.0


def test_edge_list_parser_accepts_a_single_edge(tmp_path) -> None:
    instance = tmp_path / "single-edge.txt"
    instance.write_text("2 1\n1 2 4.5\n", encoding="utf-8")

    graph = WeightedGraph.from_edge_list(instance)

    assert graph.vertex_count == 2
    assert graph.cut_value(np.array([-1, 1], dtype=np.int8)) == 4.5


@pytest.mark.parametrize(
    "contents, message",
    [
        ("3 2\n1 2 1\n2 1 2\n", "duplicate edges"),
        ("3 1\n1 1 1\n", "self-loops"),
        ("3 2\n1 2 1\n", "declares 2 edges"),
    ],
)
def test_edge_list_parser_rejects_invalid_instances(
    tmp_path, contents: str, message: str
) -> None:
    instance = tmp_path / "invalid.txt"
    instance.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        WeightedGraph.from_edge_list(instance)


def test_bundled_instances_follow_the_edge_list_contract() -> None:
    instance_directory = Path(__file__).parents[1] / "data" / "instances"

    for instance in instance_directory.glob("*.txt"):
        graph = WeightedGraph.from_edge_list(instance)
        assert len(graph.edges) > 0

    graph = make_graph()

    with pytest.raises(ValueError, match="-1 or 1"):
        graph.cut_value(np.array([0, 1, -1], dtype=np.int8))
