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


def make_distance_log_transition_matrices_4state(
    distances: np.ndarray,
    lam_nuc: float = 73.0,
    lam_linker: float = 20.0,
    lam_open: float = 80.0,
    lam_tf: float = 12.0,
    p_nuc_to_linker: float = 0.7,
    p_open_to_tf: float = 0.05,
) -> np.ndarray:
    """Build per-step 4x4 log-transition matrices.

    States: OPEN (0), NUCLEOSOME (1), LINKER (2), TF_BOUND (3)

    Topology:
        OPEN ↔ LINKER ↔ NUC     (LINKER bridges accessible and nucleosome regions)
        NUC  → LINKER → NUC     (nucleosome arrays with short linkers)
        OPEN ↔ TF_BOUND ↔ OPEN  (TF footprints in accessible regions)

    No direct OPEN ↔ NUC transitions. NUC must always be flanked by LINKER,
    which prevents short nucleosome calls inside open/NDR regions.

    Args:
        distances: (T-1,) inter-position distances in bp
        lam_nuc: nucleosome dwell length scale
        lam_linker: linker dwell length scale (~15bp, short)
        lam_open: open chromatin dwell length scale (~100bp)
        lam_tf: TF footprint dwell length scale (~20bp, short)
        p_nuc_to_linker: when leaving NUC, always goes to LINKER (=1.0, unused)
        p_open_to_tf: when leaving OPEN, probability of entering TF_BOUND vs LINKER

    Returns:
        log_trans_seq: (T-1, 4, 4) log-transition matrices
    """
    distances = np.asarray(distances, dtype=np.float64)
    EPS = 1e-10

    p_stay_nuc = np.clip(np.exp(-distances / lam_nuc), EPS, 1.0 - EPS)
    p_stay_linker = np.clip(np.exp(-distances / lam_linker), EPS, 1.0 - EPS)
    p_stay_open = np.clip(np.exp(-distances / lam_open), EPS, 1.0 - EPS)
    p_stay_tf = np.clip(np.exp(-distances / lam_tf), EPS, 1.0 - EPS)

    p_leave_nuc = 1.0 - p_stay_nuc
    p_leave_linker = 1.0 - p_stay_linker
    p_leave_open = 1.0 - p_stay_open
    p_leave_tf = 1.0 - p_stay_tf

    T_minus_1 = len(distances)
    trans = np.empty((T_minus_1, 4, 4))

    # p_open_to_tf is reused: when leaving OPEN, prob of TF vs LINKER
    # p_nuc_to_linker is unused now (NUC always exits to LINKER)
    # We add p_linker_to_open: when leaving LINKER, prob of OPEN vs NUC
    # For now, use (1 - p_nuc_to_linker) as p_linker_to_open for backward compat
    p_linker_to_open = 1.0 - p_nuc_to_linker

    # From OPEN (0): stay, or leave to LINKER or TF_BOUND (no direct OPEN->NUC)
    trans[:, 0, 0] = p_stay_open                            # OPEN -> OPEN
    trans[:, 0, 1] = EPS                                     # OPEN -> NUC (forbidden)
    trans[:, 0, 2] = p_leave_open * (1.0 - p_open_to_tf)   # OPEN -> LINKER
    trans[:, 0, 3] = p_leave_open * p_open_to_tf            # OPEN -> TF_BOUND

    # From NUCLEOSOME (1): stay, or leave to LINKER only (no direct NUC->OPEN)
    trans[:, 1, 0] = EPS                                     # NUC -> OPEN (forbidden)
    trans[:, 1, 1] = p_stay_nuc                              # NUC -> NUC
    trans[:, 1, 2] = p_leave_nuc                             # NUC -> LINKER
    trans[:, 1, 3] = EPS                                     # NUC -> TF_BOUND (forbidden)

    # From LINKER (2): stay, or leave to NUC or OPEN (bridge between regimes)
    trans[:, 2, 0] = p_leave_linker * p_linker_to_open      # LINKER -> OPEN
    trans[:, 2, 1] = p_leave_linker * (1.0 - p_linker_to_open)  # LINKER -> NUC
    trans[:, 2, 2] = p_stay_linker                           # LINKER -> LINKER
    trans[:, 2, 3] = EPS                                     # LINKER -> TF_BOUND (forbidden)

    # From TF_BOUND (3): stay, or leave to OPEN only
    trans[:, 3, 0] = p_leave_tf                              # TF_BOUND -> OPEN
    trans[:, 3, 1] = EPS                                     # TF_BOUND -> NUC (forbidden)
    trans[:, 3, 2] = EPS                                     # TF_BOUND -> LINKER (forbidden)
    trans[:, 3, 3] = p_stay_tf                               # TF_BOUND -> TF_BOUND

    # Renormalize rows
    row_sums = trans.sum(axis=2, keepdims=True)
    trans = trans / row_sums

    return np.log(trans)


def make_log_initial_probs_4state(
    p_open: float = 0.3, p_nuc: float = 0.5, p_linker: float = 0.15, p_tf: float = 0.05
) -> np.ndarray:
    """Log initial state probabilities for 4-state model."""
    probs = np.array([p_open, p_nuc, p_linker, p_tf])
    probs = probs / probs.sum()
    return np.log(probs)
