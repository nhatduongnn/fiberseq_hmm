"""Strand-aware A/T position enumeration and observation vector construction."""

import numpy as np


def get_observable_positions(ref_seq: str, strand: str) -> np.ndarray:
    """Return 0-based positions of observable adenines for a given strand.

    Watson (+): A positions on + strand
    Crick  (-): T positions on + strand (= A on - strand)
    """
    ref_seq = ref_seq.upper()
    target = 'A' if strand == '+' else 'T'
    return np.array([i for i, base in enumerate(ref_seq) if base == target], dtype=np.int64)


def build_observation_vector(observable_positions: np.ndarray, methylated_positions: set) -> np.ndarray:
    """Build binary observation vector: 1 if methylated, 0 if not."""
    return np.array([1 if pos in methylated_positions else 0 for pos in observable_positions], dtype=np.int8)


def build_soft_observation_vector(observable_positions: np.ndarray, meth_qual: dict) -> np.ndarray:
    """Build soft observation vector using quality scores.

    Args:
        observable_positions: array of genomic positions
        meth_qual: dict mapping position -> quality score (0.0-1.0)
            Positions not in dict are treated as unmethylated (0.0).

    Returns:
        float64 array of quality scores (0.0 for unmethylated, qual for methylated)
    """
    return np.array([meth_qual.get(pos, 0.0) for pos in observable_positions], dtype=np.float64)


def get_inter_observation_distances(observable_positions: np.ndarray) -> np.ndarray:
    """Return array of distances between consecutive observable positions."""
    if len(observable_positions) < 2:
        return np.array([], dtype=np.int64)
    return np.diff(observable_positions)
