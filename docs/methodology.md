# Methodology

## Objective

For an undirected graph with edge weights `w_ij` and spin assignment
`s_i ∈ {-1, +1}`, Max-Cut is evaluated in original input units:

```text
cut(s) = Σ_(i,j)∈E w_ij · (1 - s_i · s_j) / 2
```

An edge contributes its weight exactly when its endpoints belong to opposite
partitions. All solvers return this raw cut value, so results are comparable
within the same graph instance without hidden normalization.

## Algorithms

| Algorithm | Role | Randomness |
| --- | --- | --- |
| `random` | Baseline random partition | One seeded assignment |
| `greedy-local-search` | Discrete single-vertex improvement | Seeded initial partition |
| `projected-gradient-ascent` | Box-relaxed objective, then discrete rounding | Seeded continuous start |
| `simulated-quantum-annealing` | Suzuki-Trotter Ising heuristic | Seeded layer states and proposals |

The projected-gradient solver optimizes a relaxation on `[-1, 1]^n` and keeps
the best rounded assignment it observes. It is a heuristic, not an exact solver.

SQA uses the Ising energy `Σ w_ij s_i s_j`, whose minimization differs from
Max-Cut only by a constant and a positive scale. Its transverse-field schedule
remains strictly positive because the coupling expression is singular at zero.

## Reproducibility

A benchmark has one `master_seed`. It deterministically derives an independent
seed for each solver via `numpy.random.SeedSequence`, and records it in the
result. Re-run a command with the same package version, input, configuration,
and master seed to reproduce assignments and cut values. Wall-clock timings are
machine-dependent.

## Input contract

Instances are UTF-8 text files:

```text
<vertex-count> <edge-count>
<one-based-u> <one-based-v> <finite-weight>
...
```

The parser rejects malformed headers, mismatched edge counts, invalid endpoint
indices, self-loops, non-finite weights, and duplicate undirected edges.
Negative weights are accepted, but standard non-negative-weight approximation
guarantees do not apply to such inputs.
