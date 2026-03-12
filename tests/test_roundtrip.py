"""Roundtrip test: simulate data, run Baum-Welch, verify parameter recovery."""

import numpy as np
from fiberseq_hmm.simulate import generate_fibers
from fiberseq_hmm.hmm import baum_welch
from fiberseq_hmm.emissions import make_log_emission_matrix
from fiberseq_hmm.transitions import make_log_transition_matrix, make_log_initial_probs


def test_roundtrip_parameter_recovery():
    """Generate synthetic data from known parameters, recover them with Baum-Welch."""
    # True parameters
    true_p_stay = 0.9
    true_p_meth_open = 0.85
    true_p_meth_protected = 0.1

    trans_matrix = np.array([[true_p_stay, 1 - true_p_stay],
                              [1 - true_p_stay, true_p_stay]])
    emit_matrix = np.array([[1 - true_p_meth_open, true_p_meth_open],
                             [1 - true_p_meth_protected, true_p_meth_protected]])
    init_probs = np.array([0.5, 0.5])

    # Generate data
    fibers = generate_fibers(
        n_fibers=500,
        n_positions=100,
        trans_matrix=trans_matrix,
        emission_probs=emit_matrix,
        init_probs=init_probs,
        seed=42
    )

    obs_list = [obs for _, obs in fibers]

    # Start from deliberately offset initial guesses
    init_log_trans = make_log_transition_matrix(p_stay=0.7)
    init_log_emit = make_log_emission_matrix(p_meth_open=0.6, p_meth_protected=0.3)
    init_log_init = make_log_initial_probs(p_open=0.5)

    # Run Baum-Welch
    learned_trans, learned_emit, learned_init, ll_history = baum_welch(
        obs_list,
        init_log_trans.copy(),
        init_log_emit.copy(),
        init_log_init.copy(),
        max_iter=50,
        tol=1e-6
    )

    # Convert back to probability space
    recovered_trans = np.exp(learned_trans)
    recovered_emit = np.exp(learned_emit)

    # Check parameter recovery within 10%
    assert abs(recovered_trans[0, 0] - true_p_stay) < 0.1, \
        f"p_stay recovery: {recovered_trans[0, 0]:.3f} vs {true_p_stay}"

    assert abs(recovered_emit[0, 1] - true_p_meth_open) < 0.1, \
        f"p_meth_open recovery: {recovered_emit[0, 1]:.3f} vs {true_p_meth_open}"

    assert abs(recovered_emit[1, 1] - true_p_meth_protected) < 0.1, \
        f"p_meth_protected recovery: {recovered_emit[1, 1]:.3f} vs {true_p_meth_protected}"

    # Log-likelihood should increase monotonically
    for i in range(1, len(ll_history)):
        assert ll_history[i] >= ll_history[i - 1] - 1e-6, \
            f"LL decreased at iteration {i}: {ll_history[i]} < {ll_history[i-1]}"


def test_roundtrip_strong_signal():
    """Near-perfect emission separation should be easy to recover."""
    trans_matrix = np.array([[0.95, 0.05], [0.05, 0.95]])
    emit_matrix = np.array([[0.01, 0.99], [0.99, 0.01]])
    init_probs = np.array([0.5, 0.5])

    fibers = generate_fibers(200, 50, trans_matrix, emit_matrix, init_probs, seed=123)
    obs_list = [obs for _, obs in fibers]

    learned_trans, learned_emit, learned_init, ll_history = baum_welch(
        obs_list,
        make_log_transition_matrix(0.8).copy(),
        make_log_emission_matrix(0.7, 0.2).copy(),
        make_log_initial_probs(0.5).copy(),
        max_iter=50
    )

    recovered_emit = np.exp(learned_emit)
    # Should recover near-perfect separation
    assert recovered_emit[0, 1] > 0.9, f"OPEN emit too low: {recovered_emit[0, 1]:.3f}"
    assert recovered_emit[1, 1] < 0.2, f"PROTECTED emit too high: {recovered_emit[1, 1]:.3f}"
