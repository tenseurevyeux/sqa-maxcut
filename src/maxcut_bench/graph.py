"""Weighted undirected graph representation and strict edge-list parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SpinAssignment = NDArray[np.int8]


@dataclass(frozen=True, slots=True)
class WeightedGraph:
    """An immutable weighted undirected graph with zero-based edge endpoints.

    The text format starts with ``<vertex_count> <edge_count>``. Every following
    non-empty line must contain ``<one-based_u> <one-based_v> <weight>``.
    Duplicate edges and self-loops are rejected to keep each objective term
    unambiguous.
    """

    vertex_count: int
    edges: NDArray[np.int64]
    weights: NDArray[np.float64]
    _matrix: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        edges = np.asarray(self.edges, dtype=np.int64)
        weights = np.asarray(self.weights, dtype=np.float64)
        if self.vertex_count <= 0:
            raise ValueError("vertex_count must be positive")
        if edges.ndim != 2 or edges.shape[1:] != (2,):
            raise ValueError("edges must have shape (edge_count, 2)")
        if weights.shape != (len(edges),):
            raise ValueError("weights must contain one value per edge")
        if not np.isfinite(weights).all():
            raise ValueError("edge weights must be finite")
        if np.any(edges < 0) or np.any(edges >= self.vertex_count):
            raise ValueError("edge endpoints are outside the vertex range")
        if np.any(edges[:, 0] >= edges[:, 1]):
            raise ValueError("edges must be ordered pairs with distinct endpoints")
        if len({tuple(edge) for edge in edges.tolist()}) != len(edges):
            raise ValueError("duplicate edges are not allowed")

        matrix = np.zeros((self.vertex_count, self.vertex_count), dtype=np.float64)
        matrix[edges[:, 0], edges[:, 1]] = weights
        matrix[edges[:, 1], edges[:, 0]] = weights
        edges.setflags(write=False)
        weights.setflags(write=False)
        matrix.setflags(write=False)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "_matrix", matrix)

    @classmethod
    def from_edge_list(cls, path: str | Path) -> WeightedGraph:
        """Load a graph from the documented one-based weighted edge-list format."""
        source = Path(path)
        lines = [
            line.strip() for line in source.read_text(encoding="utf-8").splitlines()
        ]
        lines = [line for line in lines if line]
        if not lines:
            raise ValueError(f"{source}: the file is empty")

        header = lines[0].split()
        if len(header) != 2:
            raise ValueError(f"{source}: header must contain vertex and edge counts")
        try:
            vertex_count, edge_count = (int(value) for value in header)
        except ValueError as error:
            raise ValueError(f"{source}: header counts must be integers") from error
        if vertex_count <= 0 or edge_count < 0:
            raise ValueError(f"{source}: invalid vertex or edge count")
        if len(lines) - 1 != edge_count:
            raise ValueError(
                f"{source}: header declares {edge_count} edges, found {len(lines) - 1}"
            )

        edges: list[tuple[int, int]] = []
        weights: list[float] = []
        for line_number, line in enumerate(lines[1:], start=2):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"{source}:{line_number}: expected three fields")
            try:
                left, right = int(fields[0]), int(fields[1])
                weight = float(fields[2])
            except ValueError as error:
                raise ValueError(
                    f"{source}:{line_number}: invalid edge values"
                ) from error
            if not 1 <= left <= vertex_count or not 1 <= right <= vertex_count:
                raise ValueError(
                    f"{source}:{line_number}: endpoint is outside the range"
                )
            if left == right:
                raise ValueError(
                    f"{source}:{line_number}: self-loops are not supported"
                )
            if not np.isfinite(weight):
                raise ValueError(f"{source}:{line_number}: weight must be finite")
            edge = (min(left - 1, right - 1), max(left - 1, right - 1))
            edges.append(edge)
            weights.append(weight)

        edge_array = np.asarray(edges, dtype=np.int64).reshape((-1, 2))
        return cls(vertex_count, edge_array, np.asarray(weights, dtype=np.float64))

    @property
    def matrix(self) -> NDArray[np.float64]:
        """Return the immutable symmetric weighted adjacency matrix."""
        return self._matrix

    def cut_value(self, assignment: SpinAssignment | NDArray[np.integer]) -> float:
        """Return the raw weighted Max-Cut objective for a spin assignment."""
        spins = self.validate_assignment(assignment)
        separated = spins[self.edges[:, 0]] != spins[self.edges[:, 1]]
        return float(self.weights[separated].sum())

    def validate_assignment(
        self, assignment: SpinAssignment | NDArray[np.integer]
    ) -> SpinAssignment:
        """Validate and return a read-only spin vector containing only -1 and 1."""
        spins = np.asarray(assignment, dtype=np.int8)
        if spins.shape != (self.vertex_count,):
            raise ValueError(f"assignment must have shape ({self.vertex_count},)")
        if not np.all((spins == -1) | (spins == 1)):
            raise ValueError("assignment values must be -1 or 1")
        spins = spins.copy()
        spins.setflags(write=False)
        return spins
