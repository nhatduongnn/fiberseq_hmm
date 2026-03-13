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


def make_distance_log_transition_matrices_3state(
    distances: np.ndarray,
    lam_nuc: float = 97.0,
    lam_tf: float = 15.0,
    p_enter_tf: float = 0.05,
) -> np.ndarray:
    """Build per-step 3x3 log-transition matrices for OPEN/NUCLEOSOME/TF_BOUND.

    Topology:
        OPEN -> {OPEN, NUCLEOSOME, TF_BOUND}
        NUCLEOSOME -> {OPEN, NUCLEOSOME}  (no direct NUCLEOSOME->TF_BOUND)
        TF_BOUND -> {OPEN, TF_BOUND}      (no direct TF_BOUND->NUCLEOSOME)

    Args:
        distances: (T-1,) inter-position distances in bp
        lam_nuc: characteristic length for nucleosome dwell (~97bp)
        lam_tf: characteristic length for TF dwell (~15bp)
        p_enter_tf: probability of entering TF_BOUND when leaving OPEN

    Returns:
        log_trans_seq: (T-1, 3, 3) log-transition matrices
    """
    distances = np.asarray(distances, dtype=np.float64)
    EPS = 1e-10

    p_stay_nuc = np.clip(np.exp(-distances / lam_nuc), EPS, 1.0 - EPS)
    p_stay_tf = np.clip(np.exp(-distances / lam_tf), EPS, 1.0 - EPS)
    p_leave_nuc = 1.0 - p_stay_nuc
    p_leave_tf = 1.0 - p_stay_tf

    T_minus_1 = len(distances)
    trans = np.empty((T_minus_1, 3, 3))

    # From OPEN (row 0): can go to NUCLEOSOME or TF_BOUND
    # Use p_stay_nuc as the "stay in open/nuc regime" probability
    # When leaving open: split between NUCLEOSOME and TF_BOUND
    trans[:, 0, 0] = p_stay_nuc                          # OPEN -> OPEN
    trans[:, 0, 1] = p_leave_nuc * (1.0 - p_enter_tf)   # OPEN -> NUCLEOSOME
    trans[:, 0, 2] = p_leave_nuc * p_enter_tf            # OPEN -> TF_BOUND

    # From NUCLEOSOME (row 1): exits to OPEN only
    trans[:, 1, 0] = p_leave_nuc                         # NUCLEOSOME -> OPEN
    trans[:, 1, 1] = p_stay_nuc                          # NUCLEOSOME -> NUCLEOSOME
    trans[:, 1, 2] = EPS                                 # NUCLEOSOME -> TF_BOUND (forbidden)

    # From TF_BOUND (row 2): exits to OPEN only
    trans[:, 2, 0] = p_leave_tf                          # TF_BOUND -> OPEN
    trans[:, 2, 1] = EPS                                 # TF_BOUND -> NUCLEOSOME (forbidden)
    trans[:, 2, 2] = p_stay_tf                           # TF_BOUND -> TF_BOUND

    # Renormalize rows to ensure they sum to 1
    row_sums = trans.sum(axis=2, keepdims=True)
    trans = trans / row_sums

    return np.log(trans)


def make_log_initial_probs_3state(
    p_open: float = 0.5, p_nuc: float = 0.45, p_tf: float = 0.05
) -> np.ndarray:
    """Log initial state probabilities for 3-state model."""
    probs = np.array([p_open, p_nuc, p_tf])
    probs = probs / probs.sum()  # normalize
    return np.log(probs)
