"""Tests for HMM core algorithms with hand-verified examples."""

import numpy as np
from fiberseq_hmm.hmm import forward, backward, forward_backward, viterbi, log_likelihood


def _toy_params():
    """Simple 2-state, 2-observation HMM for testing.

    States: 0=OPEN, 1=PROTECTED
    Observations: 0=unmethylated, 1=methylated

    Transition:  OPEN->OPEN=0.7, OPEN->PROT=0.3, PROT->OPEN=0.4, PROT->PROT=0.6
    Emission:    OPEN: P(meth)=0.9, PROT: P(meth)=0.1
    Initial:     P(OPEN)=0.6, P(PROT)=0.4
    """
    log_trans = np.log(np.array([[0.7, 0.3], [0.4, 0.6]]))
    log_emit = np.log(np.array([[0.1, 0.9], [0.9, 0.1]]))
    log_init = np.log(np.array([0.6, 0.4]))
    return log_trans, log_emit, log_init


def test_forward_shape():
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1], dtype=np.int8)
    log_alpha = forward(log_trans, log_emit, log_init, obs)
    assert log_alpha.shape == (3, 2)


def test_backward_shape():
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1], dtype=np.int8)
    log_beta = backward(log_trans, log_emit, obs)
    assert log_beta.shape == (3, 2)


def test_forward_backward_posteriors_sum_to_one():
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1], dtype=np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    # Each row should sum to 1
    np.testing.assert_allclose(posteriors.sum(axis=1), np.ones(3), atol=1e-10)


def test_forward_backward_posteriors_range():
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1], dtype=np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    assert np.all(posteriors >= 0)
    assert np.all(posteriors <= 1)


def test_forward_hand_computed():
    """Hand-verify first step of forward algorithm."""
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1], dtype=np.int8)
    log_alpha = forward(log_trans, log_emit, log_init, obs)

    # t=0: alpha[0, OPEN] = P(OPEN) * P(obs=1|OPEN) = 0.6 * 0.9 = 0.54
    # t=0: alpha[0, PROT] = P(PROT) * P(obs=1|PROT) = 0.4 * 0.1 = 0.04
    np.testing.assert_allclose(np.exp(log_alpha[0, 0]), 0.54, atol=1e-10)
    np.testing.assert_allclose(np.exp(log_alpha[0, 1]), 0.04, atol=1e-10)


def test_log_likelihood_consistency():
    """Log-likelihood from forward should match backward computation."""
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 0, 1, 0, 1], dtype=np.int8)

    log_alpha = forward(log_trans, log_emit, log_init, obs)
    log_beta = backward(log_trans, log_emit, obs)

    ll_forward = log_likelihood(log_alpha)

    # LL from backward: sum_i alpha[0,i] * beta[0,i] (but via first time step)
    # Actually: sum_i init[i] * emit[i,obs[0]] * beta[0,i]
    ll_from_t0 = np.logaddexp(
        log_init[0] + log_emit[0, obs[0]] + log_beta[0, 0],
        log_init[1] + log_emit[1, obs[0]] + log_beta[0, 1]
    )

    np.testing.assert_allclose(ll_forward, ll_from_t0, atol=1e-10)


def test_viterbi_path():
    """Viterbi should return OPEN for methylated, PROTECTED for unmethylated."""
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1, 1, 1, 0, 0, 0, 1, 1], dtype=np.int8)
    path, log_prob = viterbi(log_trans, log_emit, log_init, obs)

    assert path.shape == (8,)
    # First three (methylated) should be OPEN (0)
    assert np.all(path[:3] == 0)
    # Middle three (unmethylated) should be PROTECTED (1)
    assert np.all(path[3:6] == 1)
    # Last two (methylated) should be OPEN (0)
    assert np.all(path[6:] == 0)
    # Log probability should be finite and negative
    assert np.isfinite(log_prob)
    assert log_prob < 0


def test_viterbi_single_observation():
    log_trans, log_emit, log_init = _toy_params()
    obs = np.array([1], dtype=np.int8)
    path, log_prob = viterbi(log_trans, log_emit, log_init, obs)
    assert path.shape == (1,)
    assert path[0] == 0  # OPEN more likely for methylated
    assert np.isfinite(log_prob)


def test_forward_backward_all_methylated():
    """All methylated observations should have high OPEN posterior."""
    log_trans, log_emit, log_init = _toy_params()
    obs = np.ones(10, dtype=np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    # Middle positions should strongly favor OPEN
    assert np.all(posteriors[2:8, 0] > 0.9)


def test_forward_backward_all_unmethylated():
    """All unmethylated observations should have high PROTECTED posterior."""
    log_trans, log_emit, log_init = _toy_params()
    obs = np.zeros(10, dtype=np.int8)
    posteriors = forward_backward(log_trans, log_emit, log_init, obs)
    # Middle positions should strongly favor PROTECTED
    assert np.all(posteriors[2:8, 1] > 0.9)
