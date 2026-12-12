"""Command-line interface for reproducible Max-Cut benchmarks."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

from maxcut_bench.benchmark import BenchmarkConfig, run_benchmark
from maxcut_bench.graph import WeightedGraph


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Benchmark weighted Max-Cut heuristics on an edge-list instance."
    )
    parser.add_argument(
        "instance", type=Path, help="Path to a weighted edge-list file."
    )
    parser.add_argument("--seed", type=int, default=1_984, help="Master random seed.")
    parser.add_argument(
        "--steps", type=int, default=100, help="Number of SQA annealing steps."
    )
    parser.add_argument("--layers", type=int, default=10, help="Number of SQA layers.")
    parser.add_argument(
        "--csv", type=Path, help="Optional path for machine-readable benchmark results."
    )
    return parser


def _rows(records: list) -> list[dict[str, str | float | int]]:
    return [
        {
            "algorithm": record.result.algorithm,
            "cut_value": record.result.cut_value,
            "elapsed_seconds": record.result.elapsed_seconds,
            "iterations": record.result.iterations,
            "derived_seed": record.derived_seed,
        }
        for record in records
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    graph = WeightedGraph.from_edge_list(args.instance)
    config = BenchmarkConfig(
        master_seed=args.seed,
        annealing_steps=args.steps,
        layers=args.layers,
    )
    records = sorted(
        run_benchmark(graph, config),
        key=lambda record: record.result.cut_value,
        reverse=True,
    )
    rows = _rows(records)
    print(
        f"Instance: {args.instance} ({graph.vertex_count} vertices, "
        f"{len(graph.edges)} edges)"
    )
    print(f"{'Algorithm':<30} {'Cut value':>12} {'Seconds':>12} {'Iterations':>12}")
    print("-" * 72)
    for row in rows:
        print(
            f"{row['algorithm']:<30} {row['cut_value']:>12.3f} "
            f"{row['elapsed_seconds']:>12.6f} {row['iterations']:>12}"
        )
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
