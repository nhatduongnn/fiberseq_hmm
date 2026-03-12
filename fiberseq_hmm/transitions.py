"""Fixed 2x2 transition matrix for OPEN/PROTECTED states."""

import numpy as np


def make_log_transition_matrix(p_stay: float = 0.95) -> np.ndarray:
    """Build 2x2 log-transition matrix.

    log_trans[i, j] = log P(state_t = j | state_{t-1} = i)

    Both states use the same stay/switch probability:
        OPEN -> OPEN:       p_stay
        OPEN -> PROTECTED:  1 - p_stay
        PROTECTED -> OPEN:  1 - p_stay
        PROTECTED -> PROTECTED: p_stay
    """
    p_switch = 1.0 - p_stay
    log_trans = np.array([
        [np.log(p_stay), np.log(p_switch)],
        [np.log(p_switch), np.log(p_stay)]
    ])
    return log_trans


def make_distance_log_transition_matrices(distances: np.ndarray, lam: float = 50.0) -> np.ndarray:
    """Build per-step log-transition matrices based on inter-position distances.

    Uses exponential decay model:
        P(stay in same state | distance d) = exp(-d / lambda)
        P(switch state | distance d) = 1 - exp(-d / lambda)

    Args:
        distances: (T-1,) array of distances between consecutive observable positions
        lam: characteristic length scale in bp

    Returns:
        log_trans_seq: (T-1, 2, 2) array of log-transition matrices
    """
    distances = np.asarray(distances, dtype=np.float64)
    # Clamp to avoid log(0)
    p_stay = np.clip(np.exp(-distances / lam), 1e-10, 1.0 - 1e-10)
    p_switch = 1.0 - p_stay

    T_minus_1 = len(distances)
    log_trans_seq = np.empty((T_minus_1, 2, 2))
    log_trans_seq[:, 0, 0] = np.log(p_stay)
    log_trans_seq[:, 0, 1] = np.log(p_switch)
    log_trans_seq[:, 1, 0] = np.log(p_switch)
    log_trans_seq[:, 1, 1] = np.log(p_stay)

    return log_trans_seq


def make_log_initial_probs(p_open: float = 0.5) -> np.ndarray:
    """Log initial state probabilities."""
    return np.array([np.log(p_open), np.log(1.0 - p_open)])
