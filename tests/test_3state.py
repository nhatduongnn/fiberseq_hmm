"""Tests for 3-state HMM (OPEN / NUCLEOSOME / TF_BOUND)."""

import numpy as np
from scipy.special import logsumexp

from fiberseq_hmm.emissions import (
    OPEN, NUCLEOSOME, TF_BOUND, METHYLATED, UNMETHYLATED,
    make_kmer_log_emission_seq_3state,
)
from fiberseq_hmm.transitions import (
    make_distance_log_transition_matrices_3state,
    make_log_initial_probs_3state,
)
from fiberseq_hmm.hmm import forward, backward, forward_backward, viterbi, log_likelihood


# ── Emission tests ──────────────────────────────────────────────────────────

def test_emission_3state_shape():
    rates = np.full(20, 0.1)
    log_emit = make_kmer_log_emission_seq_3state(rates, open_enrichment=5.0)
    assert log_emit.shape == (20, 3, 2)


def test_emission_3state_normalized():
    """Each (state, :) row should sum to 1 in probability space."""
    rates = np.random.default_rng(0).uniform(0.01, 0.3, size=50)
    log_emit = make_kmer_log_emission_seq_3state(rates, open_enrichment=4.0,
                                                  p_meth_nuc=0.03, p_meth_tf=0.05)
    probs = np.exp(log_emit)
    row_sums = probs.sum(axis=2)  # (T, 3)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


def test_emission_3state_open_higher_than_nuc():
    """OPEN emission for methylation should be higher than NUCLEOSOME."""
    rates = np.full(10, 0.15)
    log_emit = make_kmer_log_emission_seq_3state(rates, open_enrichment=5.0,
                                                  p_meth_nuc=0.02, p_meth_tf=0.02)
    assert np.all(log_emit[:, OPEN, METHYLATED] > log_emit[:, NUCLEOSOME, METHYLATED])


def test_emission_3state_constants():
    assert OPEN == 0
    assert NUCLEOSOME == 1
    assert TF_BOUND == 2


# ── Transition tests ────────────────────────────────────────────────────────

def test_transition_3state_shape():
    distances = np.array([10.0, 20.0, 5.0])
    log_trans = make_distance_log_transition_matrices_3state(distances)
    assert log_trans.shape == (3, 3, 3)


def test_transition_3state_rows_sum_to_one():
    distances = np.random.default_rng(1).uniform(1, 100, size=30)
    log_trans = make_distance_log_transition_matrices_3state(
        distances, lam_nuc=97.0, lam_tf=15.0, p_enter_tf=0.1)
    probs = np.exp(log_trans)
    row_sums = probs.sum(axis=2)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


def test_transition_3state_topology():
    """NUCLEOSOME <-> TF_BOUND should be near zero."""
    distances = np.array([20.0, 50.0])
    log_trans = make_distance_log_transition_matrices_3state(distances)
    probs = np.exp(log_trans)
    # NUCLEOSOME -> TF_BOUND should be tiny
    assert np.all(probs[:, 1, 2] < 1e-5)
    # TF_BOUND -> NUCLEOSOME should be tiny
    assert np.all(probs[:, 2, 1] < 1e-5)


def test_transition_3state_short_distance_high_stay():
    """Very short distances should give high stay probability."""
    distances = np.array([1.0])
    log_trans = make_distance_log_transition_matrices_3state(
        distances, lam_nuc=97.0, lam_tf=15.0)
    probs = np.exp(log_trans)
    assert probs[0, 0, 0] > 0.95  # OPEN stays open
    assert probs[0, 1, 1] > 0.95  # NUC stays nuc
    assert probs[0, 2, 2] > 0.9   # TF stays TF


def test_transition_3state_long_distance_leaves():
    """Very long distances should give high leave probability."""
    distances = np.array([500.0])
    log_trans = make_distance_log_transition_matrices_3state(
        distances, lam_nuc=97.0, lam_tf=15.0)
    probs = np.exp(log_trans)
    # NUC should mostly leave
    assert probs[0, 1, 0] > 0.9
    # TF should definitely leave
    assert probs[0, 2, 0] > 0.99


# ── Initial probs tests ─────────────────────────────────────────────────────

def test_initial_probs_3state_sum():
    log_init = make_log_initial_probs_3state(0.5, 0.45, 0.05)
    np.testing.assert_allclose(np.exp(logsumexp(log_init)), 1.0, atol=1e-10)


def test_initial_probs_3state_values():
    log_init = make_log_initial_probs_3state(0.5, 0.45, 0.05)
    probs = np.exp(log_init)
    np.testing.assert_allclose(probs, [0.5, 0.45, 0.05], atol=1e-10)


# ── Forward/Viterbi integration with 3 states ──────────────────────────────

def _make_3state_params(T=20):
    """Build a complete 3-state HMM parameter set for testing."""
    rng = np.random.default_rng(42)
    kmer_rates = rng.uniform(0.05, 0.2, size=T)
    distances = rng.uniform(5, 50, size=T - 1)

    log_emit = make_kmer_log_emission_seq_3state(kmer_rates, open_enrichment=5.0,
                                                  p_meth_nuc=0.02, p_meth_tf=0.03)
    log_trans = make_distance_log_transition_matrices_3state(
        distances, lam_nuc=97.0, lam_tf=15.0, p_enter_tf=0.05)
    log_init = make_log_initial_probs_3state(0.5, 0.45, 0.05)
    return log_trans, log_emit, log_init


def test_forward_3state_shape():
    log_trans, log_emit, log_init = _make_3state_params(T=20)
    obs = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    log_alpha = forward(log_trans, log_emit, log_init, obs)
    assert log_alpha.shape == (20, 3)


def test_forward_backward_3state_posteriors():
    log_trans, log_emit, log_init = _make_3state_params(T=20)
    obs = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    assert posteriors.shape == (20, 3)
    np.testing.assert_allclose(posteriors.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(posteriors >= 0)


def test_viterbi_3state_returns_valid_states():
    log_trans, log_emit, log_init = _make_3state_params(T=20)
    obs = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    path, log_prob = viterbi(log_trans, log_emit, log_init, obs)
    assert path.shape == (20,)
    assert set(path).issubset({0, 1, 2})
    assert np.isfinite(log_prob)
    assert log_prob < 0


def test_viterbi_3state_strong_signal():
    """With very distinct emissions, Viterbi should get the right states."""
    T = 30
    kmer_rates = np.full(T, 0.15)
    distances = np.full(T - 1, 10.0)

    log_emit = make_kmer_log_emission_seq_3state(
        kmer_rates, open_enrichment=6.0, p_meth_nuc=0.01, p_meth_tf=0.01)
    log_trans = make_distance_log_transition_matrices_3state(
        distances, lam_nuc=97.0, lam_tf=15.0, p_enter_tf=0.05)
    log_init = make_log_initial_probs_3state(0.5, 0.45, 0.05)

    # All methylated -> should be OPEN
    obs = np.ones(T, dtype=np.int8)
    path, _ = viterbi(log_trans, log_emit, log_init, obs)
    assert np.all(path == OPEN)

    # All unmethylated -> should be NUCLEOSOME (longer dwell favored)
    obs = np.zeros(T, dtype=np.int8)
    path, _ = viterbi(log_trans, log_emit, log_init, obs)
    # Should be NUCLEOSOME or TF_BOUND (both have low emission)
    # With long stretches and lam_nuc >> lam_tf, NUCLEOSOME is favored
    assert np.all((path == NUCLEOSOME) | (path == TF_BOUND))
    # Most should be NUCLEOSOME given the longer dwell
    assert np.sum(path == NUCLEOSOME) > np.sum(path == TF_BOUND)


# ── Roundtrip simulation test ──────────────────────────────────────────────

def test_3state_roundtrip_simulation():
    """Simulate 3-state data, run Baum-Welch, verify parameter recovery."""
    from fiberseq_hmm.hmm import baum_welch_kmer_3state

    rng = np.random.default_rng(42)
    n_fibers = 300
    T = 80

    # True parameters
    true_lam_nuc = 80.0
    true_lam_tf = 12.0
    true_p_enter_tf = 0.08
    true_enrichment = 5.0
    true_p_meth_nuc = 0.02
    true_p_meth_tf = 0.03
    true_init = np.array([0.5, 0.45, 0.05])

    observations_list = []
    distances_list = []
    kmer_rates_list = []

    for _ in range(n_fibers):
        kmer_rates = rng.uniform(0.05, 0.25, size=T)
        distances = rng.uniform(5, 60, size=T - 1)

        # Generate true state sequence
        states = np.zeros(T, dtype=np.int64)
        states[0] = rng.choice(3, p=true_init)

        for t in range(1, T):
            d = distances[t - 1]
            p_stay_nuc = np.exp(-d / true_lam_nuc)
            p_stay_tf = np.exp(-d / true_lam_tf)

            if states[t - 1] == OPEN:
                p_leave = 1.0 - p_stay_nuc
                probs = [p_stay_nuc, p_leave * (1 - true_p_enter_tf), p_leave * true_p_enter_tf]
            elif states[t - 1] == NUCLEOSOME:
                probs = [1.0 - p_stay_nuc, p_stay_nuc, 1e-10]
            else:  # TF_BOUND
                probs = [1.0 - p_stay_tf, 1e-10, p_stay_tf]

            probs = np.array(probs)
            probs = probs / probs.sum()
            states[t] = rng.choice(3, p=probs)

        # Generate observations
        obs = np.zeros(T, dtype=np.int8)
        for t in range(T):
            if states[t] == OPEN:
                p_meth = min(kmer_rates[t] * true_enrichment, 0.99)
            elif states[t] == NUCLEOSOME:
                p_meth = true_p_meth_nuc
            else:
                p_meth = true_p_meth_tf
            obs[t] = rng.binomial(1, p_meth)

        observations_list.append(obs)
        distances_list.append(distances)
        kmer_rates_list.append(kmer_rates)

    # Run Baum-Welch with offset initial guesses
    result = baum_welch_kmer_3state(
        observations_list, distances_list, kmer_rates_list,
        log_init=make_log_initial_probs_3state(0.4, 0.5, 0.1),
        lam_nuc=50.0,   # offset from true 80
        lam_tf=30.0,    # offset from true 12
        p_enter_tf=0.15,  # offset from true 0.08
        open_enrichment=3.0,  # offset from true 5.0
        p_meth_nuc=0.05,
        p_meth_tf=0.05,
        max_iter=30,
        tol=1e-4,
    )

    # Check parameter recovery (generous tolerances for grid search)
    assert result['lam_nuc'] > 40.0, f"lam_nuc too low: {result['lam_nuc']:.1f}"
    assert result['lam_nuc'] < 200.0, f"lam_nuc too high: {result['lam_nuc']:.1f}"
    assert result['lam_tf'] < result['lam_nuc'], \
        f"lam_tf ({result['lam_tf']:.1f}) should be < lam_nuc ({result['lam_nuc']:.1f})"

    # Enrichment should be in the right ballpark
    assert result['open_enrichment'] > 2.0, f"enrichment too low: {result['open_enrichment']:.2f}"
    assert result['open_enrichment'] < 15.0, f"enrichment too high: {result['open_enrichment']:.2f}"

    # LL should increase
    ll = result['ll_history']
    for i in range(1, len(ll)):
        assert ll[i] >= ll[i - 1] - 1.0, \
            f"LL decreased at iteration {i}: {ll[i]:.1f} < {ll[i-1]:.1f}"
