"""Emission models: P(m6A | state) for OPEN and PROTECTED states.

Supports both 1-mer (global) and k-mer (per-position) emission models.
"""

import numpy as np

# State indices (2-state)
OPEN = 0
PROTECTED = 1

# State indices (3-state)
NUCLEOSOME = 1  # alias for PROTECTED
TF_BOUND = 2

# State indices (4-state)
# OPEN = 0, NUCLEOSOME = 1 (same as above)
LINKER = 2
TF_BOUND_4 = 3  # TF_BOUND index in 4-state model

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


def make_kmer_log_emission_seq_3state(kmer_expected_rates: np.ndarray,
                                       open_enrichment: float = 5.0,
                                       p_meth_nuc: float = 0.02,
                                       p_meth_tf: float = 0.02) -> np.ndarray:
    """Build per-position log-emission matrices for 3-state model.

    States: OPEN (0), NUCLEOSOME (1), TF_BOUND (2)

    Model:
        P(meth | OPEN, pos) = min(kmer_rate[pos] * open_enrichment, 0.99)
        P(meth | NUCLEOSOME, pos) = p_meth_nuc  (constant)
        P(meth | TF_BOUND, pos) = p_meth_tf     (constant)

    Args:
        kmer_expected_rates: (T,) array of per-position baseline k-mer rates
        open_enrichment: multiplicative factor for open state
        p_meth_nuc: P(meth|NUCLEOSOME), constant across positions
        p_meth_tf: P(meth|TF_BOUND), constant across positions

    Returns:
        log_emit_seq: (T, 3, 2) array of per-position log-emission matrices
    """
    T = len(kmer_expected_rates)
    log_emit_seq = np.empty((T, 3, 2))

    p_meth_open = np.clip(kmer_expected_rates * open_enrichment, 1e-6, 1.0 - 1e-6)
    p_nuc = np.clip(p_meth_nuc, 1e-6, 1.0 - 1e-6)
    p_tf = np.clip(p_meth_tf, 1e-6, 1.0 - 1e-6)

    log_emit_seq[:, OPEN, METHYLATED] = np.log(p_meth_open)
    log_emit_seq[:, OPEN, UNMETHYLATED] = np.log(1.0 - p_meth_open)
    log_emit_seq[:, NUCLEOSOME, METHYLATED] = np.log(p_nuc)
    log_emit_seq[:, NUCLEOSOME, UNMETHYLATED] = np.log(1.0 - p_nuc)
    log_emit_seq[:, TF_BOUND, METHYLATED] = np.log(p_tf)
    log_emit_seq[:, TF_BOUND, UNMETHYLATED] = np.log(1.0 - p_tf)

    return log_emit_seq


def make_kmer_log_emission_seq_4state(kmer_expected_rates: np.ndarray,
                                       open_enrichment: float = 5.0,
                                       p_meth_nuc: float = 0.02,
                                       p_meth_tf: float = 0.02,
                                       linker_enrichment: float = None) -> np.ndarray:
    """Build per-position log-emission matrices for 4-state model.

    States: OPEN (0), NUCLEOSOME (1), LINKER (2), TF_BOUND (3)

    Emissions:
        OPEN:      highest meth (kmer_rate * open_enrichment) -- NDR, fully exposed
        NUCLEOSOME: low meth (p_meth_nuc) -- histone-wrapped
        LINKER:    moderate meth (kmer_rate * linker_enrichment) -- between nucs,
                   partially occluded by linker histones / adjacent nucleosomes
        TF_BOUND:  low meth (p_meth_tf) -- blocked by TF

    Args:
        linker_enrichment: if None, defaults to open_enrichment (backward compat).
            Set lower than open_enrichment to reflect that linker DNA is less
            accessible than NDR open chromatin.

    Returns:
        log_emit_seq: (T, 4, 2) array of per-position log-emission matrices
    """
    if linker_enrichment is None:
        linker_enrichment = open_enrichment

    T = len(kmer_expected_rates)
    log_emit_seq = np.empty((T, 4, 2))

    p_meth_open = np.clip(kmer_expected_rates * open_enrichment, 1e-6, 1.0 - 1e-6)
    p_meth_linker = np.clip(kmer_expected_rates * linker_enrichment, 1e-6, 1.0 - 1e-6)
    p_nuc = np.clip(p_meth_nuc, 1e-6, 1.0 - 1e-6)
    p_tf = np.clip(p_meth_tf, 1e-6, 1.0 - 1e-6)

    # OPEN: highest methylation (NDR)
    log_emit_seq[:, 0, METHYLATED] = np.log(p_meth_open)
    log_emit_seq[:, 0, UNMETHYLATED] = np.log(1.0 - p_meth_open)
    # NUCLEOSOME: low methylation
    log_emit_seq[:, 1, METHYLATED] = np.log(p_nuc)
    log_emit_seq[:, 1, UNMETHYLATED] = np.log(1.0 - p_nuc)
    # LINKER: moderate methylation (less than OPEN)
    log_emit_seq[:, 2, METHYLATED] = np.log(p_meth_linker)
    log_emit_seq[:, 2, UNMETHYLATED] = np.log(1.0 - p_meth_linker)
    # TF_BOUND: low methylation
    log_emit_seq[:, 3, METHYLATED] = np.log(p_tf)
    log_emit_seq[:, 3, UNMETHYLATED] = np.log(1.0 - p_tf)

    return log_emit_seq
