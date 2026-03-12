"""Emission models: P(m6A | state) for OPEN and PROTECTED states.

Supports both 1-mer (global) and k-mer (per-position) emission models.
"""

import numpy as np

# State indices
OPEN = 0
PROTECTED = 1

# Observation indices
UNMETHYLATED = 0
METHYLATED = 1

COMPLEMENT = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}


def reverse_complement(seq: str) -> str:
    return ''.join(COMPLEMENT[b] for b in reversed(seq))


def make_log_emission_matrix(p_meth_open: float = 0.8, p_meth_protected: float = 0.05) -> np.ndarray:
    """Build 2x2 log-emission matrix (global, same for all positions).

    log_emit[state, obs]:
        log_emit[OPEN, UNMETHYLATED]      = log(1 - p_meth_open)
        log_emit[OPEN, METHYLATED]        = log(p_meth_open)
        log_emit[PROTECTED, UNMETHYLATED] = log(1 - p_meth_protected)
        log_emit[PROTECTED, METHYLATED]   = log(p_meth_protected)
    """
    log_emit = np.zeros((2, 2))
    log_emit[OPEN, UNMETHYLATED] = np.log(1.0 - p_meth_open)
    log_emit[OPEN, METHYLATED] = np.log(p_meth_open)
    log_emit[PROTECTED, UNMETHYLATED] = np.log(1.0 - p_meth_protected)
    log_emit[PROTECTED, METHYLATED] = np.log(p_meth_protected)
    return log_emit


def load_kmer_model(model_path: str) -> dict:
    """Load k-mer -> methylation rate mapping from TSV."""
    import pandas as pd
    df = pd.read_csv(model_path, sep='\t')
    return dict(zip(df['kmer'], df['rate']))


def get_position_kmer_rates(ref_seq: str, positions: np.ndarray, strand: str,
                            kmer_rates: dict, k: int = 5) -> np.ndarray:
    """Get k-mer expected methylation rate for each observable position.

    Args:
        ref_seq: full reference sequence (uppercase)
        positions: genomic coordinates of observable positions
        strand: '+' (Watson) or '-' (Crick)
        kmer_rates: k-mer -> rate dict
        k: k-mer size (must be odd)

    Returns:
        rates: array of expected rates, one per position. Positions with
               unknown k-mers get the median rate.
    """
    flank = k // 2
    seq_len = len(ref_seq)
    rates = np.zeros(len(positions))
    known_rates = []

    for i, pos in enumerate(positions):
        if pos - flank < 0 or pos + flank + 1 > seq_len:
            rates[i] = np.nan
            continue

        kmer = ref_seq[pos - flank: pos + flank + 1]

        if 'N' in kmer:
            rates[i] = np.nan
            continue

        if strand == '-':
            kmer = reverse_complement(kmer)

        if kmer in kmer_rates:
            rates[i] = kmer_rates[kmer]
            known_rates.append(rates[i])
        else:
            rates[i] = np.nan

    # Fill unknowns with median
    if known_rates:
        median_rate = np.median(known_rates)
        rates[np.isnan(rates)] = median_rate

    return rates


def make_kmer_log_emission_seq(kmer_expected_rates: np.ndarray,
                                open_enrichment: float = 5.0,
                                p_meth_protected: float = 0.02) -> np.ndarray:
    """Build per-position log-emission matrices from k-mer expected rates.

    Model:
        P(meth | OPEN, pos) = min(kmer_rate[pos] * open_enrichment, 0.99)
        P(meth | PROTECTED, pos) = p_meth_protected  (constant)

    The k-mer rate is the baseline rate (measured genome-wide, includes both
    open and protected regions). In truly open chromatin, the rate is higher
    by the enrichment factor.

    Args:
        kmer_expected_rates: (T,) array of per-position baseline k-mer rates
        open_enrichment: multiplicative factor for open state
        p_meth_protected: P(meth|PROTECTED), constant across positions

    Returns:
        log_emit_seq: (T, 2, 2) array of per-position log-emission matrices
    """
    T = len(kmer_expected_rates)
    log_emit_seq = np.empty((T, 2, 2))

    p_meth_open = np.clip(kmer_expected_rates * open_enrichment, 1e-6, 1.0 - 1e-6)
    p_meth_prot = np.clip(p_meth_protected, 1e-6, 1.0 - 1e-6)

    log_emit_seq[:, OPEN, METHYLATED] = np.log(p_meth_open)
    log_emit_seq[:, OPEN, UNMETHYLATED] = np.log(1.0 - p_meth_open)
    log_emit_seq[:, PROTECTED, METHYLATED] = np.log(p_meth_prot)
    log_emit_seq[:, PROTECTED, UNMETHYLATED] = np.log(1.0 - p_meth_prot)

    return log_emit_seq
