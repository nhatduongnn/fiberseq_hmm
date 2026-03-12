"""Synthetic fiber generator for testing HMM parameter recovery."""

import numpy as np


def generate_state_sequence(n_positions: int, trans_matrix: np.ndarray,
                            init_probs: np.ndarray, rng: np.random.Generator = None) -> np.ndarray:
    """Generate a state sequence from transition matrix and initial probs."""
    if rng is None:
        rng = np.random.default_rng()

    states = np.zeros(n_positions, dtype=np.int64)
    states[0] = rng.choice(len(init_probs), p=init_probs)

    for t in range(1, n_positions):
        states[t] = rng.choice(len(init_probs), p=trans_matrix[states[t - 1]])

    return states


def generate_observations(states: np.ndarray, emission_probs: np.ndarray,
                          rng: np.random.Generator = None) -> np.ndarray:
    """Generate observations given state sequence and emission matrix.

    emission_probs[state, obs] = P(obs | state)
    For binary: emission_probs is (2, 2), obs in {0, 1}
    """
    if rng is None:
        rng = np.random.default_rng()

    obs = np.zeros(len(states), dtype=np.int8)
    for t in range(len(states)):
        obs[t] = rng.choice(emission_probs.shape[1], p=emission_probs[states[t]])

    return obs


def generate_fibers(n_fibers: int, n_positions: int,
                    trans_matrix: np.ndarray, emission_probs: np.ndarray,
                    init_probs: np.ndarray, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate multiple synthetic fibers.

    Returns list of (states, observations) tuples.
    """
    rng = np.random.default_rng(seed)
    fibers = []
    for _ in range(n_fibers):
        states = generate_state_sequence(n_positions, trans_matrix, init_probs, rng)
        obs = generate_observations(states, emission_probs, rng)
        fibers.append((states, obs))
    return fibers
