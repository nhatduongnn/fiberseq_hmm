"""Tests for 4-state HMM (OPEN / NUCLEOSOME / LINKER / TF_BOUND)."""

import numpy as np
from scipy.special import logsumexp

from fiberseq_hmm.emissions import (
    OPEN, NUCLEOSOME, LINKER, TF_BOUND_4,
    METHYLATED, UNMETHYLATED,
    make_kmer_log_emission_seq_4state,
)
from fiberseq_hmm.transitions import (
    make_distance_log_transition_matrices_4state,
    make_log_initial_probs_4state,
)
from fiberseq_hmm.hmm import forward, backward, forward_backward, viterbi, log_likelihood


# ── Emission tests ──────────────────────────────────────────────────────────

def test_emission_4state_shape():
    rates = np.full(20, 0.1)
    log_emit = make_kmer_log_emission_seq_4state(rates)
    assert log_emit.shape == (20, 4, 2)


def test_emission_4state_normalized():
    rates = np.random.default_rng(0).uniform(0.01, 0.3, size=50)
    log_emit = make_kmer_log_emission_seq_4state(rates, open_enrichment=4.0,
                                                  p_meth_nuc=0.03, p_meth_tf=0.05)
    probs = np.exp(log_emit)
    row_sums = probs.sum(axis=2)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


def test_emission_4state_open_and_linker_match():
    """OPEN and LINKER should have identical emissions (both accessible)."""
    rates = np.random.default_rng(1).uniform(0.05, 0.25, size=30)
    log_emit = make_kmer_log_emission_seq_4state(rates, open_enrichment=5.0)
    np.testing.assert_allclose(log_emit[:, 0, :], log_emit[:, 2, :], atol=1e-10)


def test_emission_4state_accessible_higher_than_protected():
    """OPEN/LINKER methylation should be higher than NUC/TF_BOUND."""
    rates = np.full(10, 0.15)
    log_emit = make_kmer_log_emission_seq_4state(rates, open_enrichment=5.0,
                                                  p_meth_nuc=0.02, p_meth_tf=0.02)
    assert np.all(log_emit[:, 0, METHYLATED] > log_emit[:, 1, METHYLATED])  # OPEN > NUC
    assert np.all(log_emit[:, 2, METHYLATED] > log_emit[:, 3, METHYLATED])  # LINKER > TF


# ── Transition tests ────────────────────────────────────────────────────────

def test_transition_4state_shape():
    distances = np.array([10.0, 20.0, 5.0])
    log_trans = make_distance_log_transition_matrices_4state(distances)
    assert log_trans.shape == (3, 4, 4)


def test_transition_4state_rows_sum_to_one():
    distances = np.random.default_rng(1).uniform(1, 100, size=30)
    log_trans = make_distance_log_transition_matrices_4state(distances)
    probs = np.exp(log_trans)
    row_sums = probs.sum(axis=2)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


def test_transition_4state_topology():
    """Check forbidden transitions are near zero."""
    distances = np.array([20.0, 50.0])
    log_trans = make_distance_log_transition_matrices_4state(distances)
    probs = np.exp(log_trans)

    # OPEN -> NUC forbidden (must go through LINKER)
    assert np.all(probs[:, 0, 1] < 1e-5)
    # NUC -> OPEN forbidden (must go through LINKER)
    assert np.all(probs[:, 1, 0] < 1e-5)
    # NUC -> TF_BOUND forbidden
    assert np.all(probs[:, 1, 3] < 1e-5)
    # LINKER -> TF_BOUND forbidden
    assert np.all(probs[:, 2, 3] < 1e-5)
    # TF_BOUND -> NUC forbidden
    assert np.all(probs[:, 3, 1] < 1e-5)
    # TF_BOUND -> LINKER forbidden
    assert np.all(probs[:, 3, 2] < 1e-5)


def test_transition_4state_linker_exits_to_nuc_or_open():
    """LINKER exits to NUC or OPEN (bridges both regimes)."""
    distances = np.array([100.0])  # long distance, should leave
    log_trans = make_distance_log_transition_matrices_4state(
        distances, lam_linker=10.0)
    probs = np.exp(log_trans)
    # LINKER -> NUC + LINKER -> OPEN should dominate (no TF_BOUND)
    assert probs[0, 2, 1] + probs[0, 2, 0] > 0.99


def test_transition_4state_tf_exits_to_open():
    """TF_BOUND should only exit to OPEN."""
    distances = np.array([100.0])
    log_trans = make_distance_log_transition_matrices_4state(
        distances, lam_tf=10.0)
    probs = np.exp(log_trans)
    # TF -> OPEN should dominate
    assert probs[0, 3, 0] > 0.99


# ── Initial probs tests ─────────────────────────────────────────────────────

def test_initial_probs_4state_sum():
    log_init = make_log_initial_probs_4state()
    np.testing.assert_allclose(np.exp(logsumexp(log_init)), 1.0, atol=1e-10)


# ── Forward/Viterbi integration with 4 states ──────────────────────────────

def _make_4state_params(T=30):
    rng = np.random.default_rng(42)
    kmer_rates = rng.uniform(0.05, 0.2, size=T)
    distances = rng.uniform(5, 50, size=T - 1)

    log_emit = make_kmer_log_emission_seq_4state(kmer_rates, open_enrichment=5.0,
                                                  p_meth_nuc=0.02, p_meth_tf=0.03)
    log_trans = make_distance_log_transition_matrices_4state(distances)
    log_init = make_log_initial_probs_4state()
    return log_trans, log_emit, log_init


def test_forward_4state_shape():
    log_trans, log_emit, log_init = _make_4state_params()
    obs = np.random.default_rng(0).integers(0, 2, size=30).astype(np.int8)
    log_alpha = forward(log_trans, log_emit, log_init, obs)
    assert log_alpha.shape == (30, 4)


def test_forward_backward_4state_posteriors():
    log_trans, log_emit, log_init = _make_4state_params()
    obs = np.random.default_rng(0).integers(0, 2, size=30).astype(np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    assert posteriors.shape == (30, 4)
    np.testing.assert_allclose(posteriors.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(posteriors >= 0)


def test_viterbi_4state_returns_valid_states():
    log_trans, log_emit, log_init = _make_4state_params()
    obs = np.random.default_rng(0).integers(0, 2, size=30).astype(np.int8)
    path, log_prob = viterbi(log_trans, log_emit, log_init, obs)
    assert path.shape == (30,)
    assert set(path).issubset({0, 1, 2, 3})
    assert np.isfinite(log_prob)


def test_viterbi_4state_strong_signal():
    """All methylated -> OPEN or LINKER; all unmethylated -> NUC or TF."""
    T = 40
    kmer_rates = np.full(T, 0.15)
    distances = np.full(T - 1, 10.0)

    log_emit = make_kmer_log_emission_seq_4state(
        kmer_rates, open_enrichment=6.0, p_meth_nuc=0.01, p_meth_tf=0.01)
    log_trans = make_distance_log_transition_matrices_4state(distances)
    log_init = make_log_initial_probs_4state()

    # All methylated -> accessible states (OPEN=0 or LINKER=2)
    obs = np.ones(T, dtype=np.int8)
    path, _ = viterbi(log_trans, log_emit, log_init, obs)
    assert np.all((path == 0) | (path == 2))

    # All unmethylated -> protected states (NUC=1 or TF=3)
    obs = np.zeros(T, dtype=np.int8)
    path, _ = viterbi(log_trans, log_emit, log_init, obs)
    assert np.all((path == 1) | (path == 3))


# ── Roundtrip simulation test ──────────────────────────────────────────────

def test_4state_roundtrip_simulation():
    """Simulate 4-state data, run Baum-Welch, verify parameter recovery."""
    from fiberseq_hmm.hmm import baum_welch_kmer_4state

    rng = np.random.default_rng(42)
    n_fibers = 300
    T = 100

    # True parameters
    true_lam_nuc = 73.0     # fixed
    true_lam_linker = 18.0
    true_lam_open = 70.0
    true_lam_tf = 10.0
    true_p_nuc_to_linker = 0.7
    true_p_open_to_tf = 0.06
    true_enrichment = 5.0
    true_p_meth_nuc = 0.02
    true_p_meth_tf = 0.03
    true_init = np.array([0.3, 0.5, 0.15, 0.05])

    observations_list = []
    distances_list = []
    kmer_rates_list = []

    for _ in range(n_fibers):
        kmer_rates = rng.uniform(0.05, 0.25, size=T)
        distances = rng.uniform(5, 60, size=T - 1)

        states = np.zeros(T, dtype=np.int64)
        states[0] = rng.choice(4, p=true_init)

        for t in range(1, T):
            d = distances[t - 1]
            p_stay_nuc = np.exp(-d / true_lam_nuc)
            p_stay_linker = np.exp(-d / true_lam_linker)
            p_stay_open = np.exp(-d / true_lam_open)
            p_stay_tf = np.exp(-d / true_lam_tf)

            if states[t - 1] == 0:  # OPEN
                p_leave = 1.0 - p_stay_open
                probs = [p_stay_open,
                         p_leave * (1 - true_p_open_to_tf),
                         1e-10,
                         p_leave * true_p_open_to_tf]
            elif states[t - 1] == 1:  # NUC
                p_leave = 1.0 - p_stay_nuc
                probs = [p_leave * (1 - true_p_nuc_to_linker),
                         p_stay_nuc,
                         p_leave * true_p_nuc_to_linker,
                         1e-10]
            elif states[t - 1] == 2:  # LINKER
                p_leave = 1.0 - p_stay_linker
                probs = [1e-10, p_leave, p_stay_linker, 1e-10]
            else:  # TF_BOUND
                p_leave = 1.0 - p_stay_tf
                probs = [p_leave, 1e-10, 1e-10, p_stay_tf]

            probs = np.array(probs)
            probs = probs / probs.sum()
            states[t] = rng.choice(4, p=probs)

        # Generate observations
        obs = np.zeros(T, dtype=np.int8)
        for t in range(T):
            if states[t] == 0 or states[t] == 2:  # OPEN or LINKER
                p_meth = min(kmer_rates[t] * true_enrichment, 0.99)
            elif states[t] == 1:  # NUC
                p_meth = true_p_meth_nuc
            else:  # TF
                p_meth = true_p_meth_tf
            obs[t] = rng.binomial(1, p_meth)

        observations_list.append(obs)
        distances_list.append(distances)
        kmer_rates_list.append(kmer_rates)

    # Run Baum-Welch with offset initial guesses
    result = baum_welch_kmer_4state(
        observations_list, distances_list, kmer_rates_list,
        log_init=make_log_initial_probs_4state(0.25, 0.45, 0.2, 0.1),
        lam_nuc=73.0,       # fixed, same as true
        lam_linker=30.0,    # offset
        lam_open=50.0,      # offset
        lam_tf=25.0,        # offset
        p_nuc_to_linker=0.5,
        p_open_to_tf=0.1,
        open_enrichment=3.0,
        p_meth_nuc=0.05,
        p_meth_tf=0.05,
        max_iter=30,
        tol=1e-4,
    )

    # lam_nuc should be unchanged (fixed)
    assert result['lam_nuc'] == 73.0

    # lam_open should be reasonable
    assert result['lam_open'] > 30.0
    assert result['lam_open'] < 200.0

    # lam_linker should be short
    assert result['lam_linker'] < 50.0

    # lam_tf should be short and < lam_open
    assert result['lam_tf'] < result['lam_open']

    # Enrichment in right ballpark
    assert result['open_enrichment'] > 2.0
    assert result['open_enrichment'] < 15.0

    # LL should generally increase
    ll = result['ll_history']
    for i in range(1, len(ll)):
        assert ll[i] >= ll[i - 1] - 1.0, \
            f"LL decreased at iteration {i}: {ll[i]:.1f} < {ll[i-1]:.1f}"
