"""
AEPDS - Particle Swarm Optimization.

A small, dependency-free PSO implementation used to tune XGBoost
hyperparameters. Each particle is a point in the continuous hyperparameter
box defined by `bounds`; `fitness_fn` should return a score to MAXIMIZE
(we use mean cross-validated F1).

This is intentionally generic -- it doesn't know anything about XGBoost --
so it's easy to unit-test in isolation (see tests at the bottom) before
wiring it to an expensive model-training fitness function.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class PSOResult:
    best_position: np.ndarray
    best_score: float
    history: List[Dict] = field(default_factory=list)  # per-iteration log


class ParticleSwarmOptimizer:
    def __init__(
        self,
        bounds: List[Tuple[float, float]],
        n_particles: int = 30,
        max_iterations: int = 100,
        inertia: float = 0.7,
        cognitive: float = 1.5,
        social: float = 1.5,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.bounds = np.array(bounds, dtype=float)  # shape (D, 2)
        self.n_particles = n_particles
        self.max_iterations = max_iterations
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.rng = np.random.default_rng(random_state)
        self.verbose = verbose
        self.dim = len(bounds)

    def _clip(self, positions: np.ndarray) -> np.ndarray:
        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        return np.clip(positions, lo, hi)

    def optimize(self, fitness_fn: Callable[[np.ndarray], float]) -> PSOResult:
        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        span = hi - lo

        # Initialize swarm uniformly inside the box.
        positions = lo + self.rng.random((self.n_particles, self.dim)) * span
        velocities = (self.rng.random((self.n_particles, self.dim)) - 0.5) * span * 0.1

        scores = np.array([fitness_fn(p) for p in positions])

        personal_best_pos = positions.copy()
        personal_best_score = scores.copy()

        gbest_idx = int(np.argmax(personal_best_score))
        global_best_pos = personal_best_pos[gbest_idx].copy()
        global_best_score = personal_best_score[gbest_idx]

        history = [{
            "iteration": 0,
            "best_score": float(global_best_score),
            "mean_score": float(scores.mean()),
        }]
        if self.verbose:
            print(f"[PSO] init  best_f1={global_best_score:.4f}  "
                  f"mean_f1={scores.mean():.4f}")

        for it in range(1, self.max_iterations + 1):
            r1 = self.rng.random((self.n_particles, self.dim))
            r2 = self.rng.random((self.n_particles, self.dim))

            velocities = (
                self.inertia * velocities
                + self.cognitive * r1 * (personal_best_pos - positions)
                + self.social * r2 * (global_best_pos - positions)
            )
            positions = self._clip(positions + velocities)

            scores = np.array([fitness_fn(p) for p in positions])

            improved = scores > personal_best_score
            personal_best_pos[improved] = positions[improved]
            personal_best_score[improved] = scores[improved]

            gbest_idx = int(np.argmax(personal_best_score))
            if personal_best_score[gbest_idx] > global_best_score:
                global_best_score = personal_best_score[gbest_idx]
                global_best_pos = personal_best_pos[gbest_idx].copy()

            history.append({
                "iteration": it,
                "best_score": float(global_best_score),
                "mean_score": float(scores.mean()),
            })
            if self.verbose and (it % max(1, self.max_iterations // 10) == 0 or it == self.max_iterations):
                print(f"[PSO] iter {it:3d}/{self.max_iterations}  "
                      f"best_f1={global_best_score:.4f}  mean_f1={scores.mean():.4f}")

        return PSOResult(best_position=global_best_pos, best_score=float(global_best_score), history=history)


def _self_test():
    """Sanity check: PSO should find the minimum of a bowl (negated for maximize)."""
    def neg_sphere(x):
        return -float(np.sum((x - 3.0) ** 2))

    pso = ParticleSwarmOptimizer(
        bounds=[(-10, 10), (-10, 10)],
        n_particles=20,
        max_iterations=40,
        verbose=False,
    )
    result = pso.optimize(neg_sphere)
    assert np.allclose(result.best_position, [3.0, 3.0], atol=0.5), result.best_position
    print("[PSO self-test] OK, found minimum near", result.best_position)


if __name__ == "__main__":
    _self_test()
