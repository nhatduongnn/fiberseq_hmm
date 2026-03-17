"""Core HMM algorithms: forward, backward, Viterbi, Baum-Welch. All log-space.

Vectorized with scipy.special.logsumexp for performance.
"""

import numpy as np
from scipy.special import logsumexp


def _get_trans_at(log_trans, t):
    """Get transition matrix at step t. Handles both 2D (fixed) and 3D (per-step)."""
    if log_trans.ndim == 3:
        return log_trans[t]
    return log_trans


def _build_emit_seq(log_emit, observations):
    """Build (T, n_states) emission log-probs for each time step.

    Handles:
        2D log_emit (n_states, n_obs): global emissions, index by observation
        3D log_emit (T, n_states, n_obs): per-position emissions, index by observation

    If observations are float (soft quality scores), computes weighted average:
        log_emit_soft[t, s] = q * log_emit[t, s, 1] + (1-q) * log_emit[t, s, 0]
    """
    is_soft = observations.dtype in (np.float32, np.float64)

    if not is_soft:
        # Binary observations: direct indexing
        if log_emit.ndim == 2:
            return log_emit[:, observations].T  # (T, n_states)
        else:
            T = len(observations)
            return log_emit[np.arange(T), :, observations]  # (T, n_states)
    else:
        # Soft observations: weighted combination
        if log_emit.ndim == 2:
            # (n_states, 2) -> broadcast
            q = observations[:, np.newaxis]  # (T, 1)
            return q * log_emit[np.newaxis, :, 1] + (1 - q) * log_emit[np.newaxis, :, 0]
        else:
            # (T, n_states, 2)
            q = observations[:, np.newaxis]  # (T, 1)
            return q * log_emit[:, :, 1] + (1 - q) * log_emit[:, :, 0]


def forward(log_trans: np.ndarray, log_emit: np.ndarray,
            log_init: np.ndarray, observations: np.ndarray) -> np.ndarray:
    """Forward algorithm in log space.

    Args:
        log_trans: (n_states, n_states) or (T-1, n_states, n_states) log transition matrix
        log_emit: (n_states, n_obs) log emission matrix
        log_init: (n_states,) log initial probabilities
        observations: (T,) integer observation sequence

    Returns:
        log_alpha: (T, n_states) forward log-probabilities
    """
    T = len(observations)
    n_states = len(log_init)
    log_alpha = np.full((T, n_states), -np.inf)

    # Precompute log emission for each time step: (T, n_states)
    log_emit_seq = _build_emit_seq(log_emit, observations)

    log_alpha[0] = log_init + log_emit_seq[0]

    for t in range(1, T):
        lt = _get_trans_at(log_trans, t - 1)
        # log_alpha[t-1] is (n_states,), lt is (n_states, n_states)
        # For each j: logsumexp over i of (log_alpha[t-1, i] + lt[i, j])
        # = logsumexp(log_alpha[t-1][:, None] + lt, axis=0)
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, np.newaxis] + lt, axis=0) + log_emit_seq[t]

    return log_alpha


def backward(log_trans: np.ndarray, log_emit: np.ndarray,
             observations: np.ndarray) -> np.ndarray:
    """Backward algorithm in log space."""
    T = len(observations)
    n_states = log_trans.shape[-1]
    log_beta = np.full((T, n_states), -np.inf)

    log_emit_seq = _build_emit_seq(log_emit, observations)

    log_beta[T - 1] = 0.0

    for t in range(T - 2, -1, -1):
        lt = _get_trans_at(log_trans, t)
        # For each i: logsumexp over j of (lt[i, j] + log_emit[j, obs[t+1]] + log_beta[t+1, j])
        vals = lt + log_emit_seq[t + 1][np.newaxis, :] + log_beta[t + 1][np.newaxis, :]
        log_beta[t] = logsumexp(vals, axis=1)

    return log_beta


def forward_backward(log_trans: np.ndarray, log_emit: np.ndarray,
                     log_init: np.ndarray, observations: np.ndarray) -> np.ndarray:
    """Compute posterior state probabilities via forward-backward."""
    log_alpha = forward(log_trans, log_emit, log_init, observations)
    log_beta = backward(log_trans, log_emit, observations)

    log_gamma = log_alpha + log_beta
    log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
    posteriors = np.exp(log_gamma - log_norm)

    return posteriors


def viterbi(log_trans: np.ndarray, log_emit: np.ndarray,
            log_init: np.ndarray, observations: np.ndarray) -> tuple[np.ndarray, float]:
    """Viterbi algorithm for MAP state sequence."""
    T = len(observations)
    n_states = len(log_init)

    log_emit_seq = _build_emit_seq(log_emit, observations)

    V = np.full((T, n_states), -np.inf)
    backptr = np.zeros((T, n_states), dtype=np.int64)

    V[0] = log_init + log_emit_seq[0]

    for t in range(1, T):
        lt = _get_trans_at(log_trans, t - 1)
        # scores[i, j] = V[t-1, i] + lt[i, j]
        scores = V[t - 1][:, np.newaxis] + lt
        backptr[t] = np.argmax(scores, axis=0)
        V[t] = scores[backptr[t], np.arange(n_states)] + log_emit_seq[t]

    path = np.zeros(T, dtype=np.int64)
    path[T - 1] = np.argmax(V[T - 1])
    log_prob = V[T - 1, path[T - 1]]

    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path, float(log_prob)


def log_likelihood(log_alpha: np.ndarray) -> float:
    """Total log-likelihood from the forward table (last row)."""
    return float(logsumexp(log_alpha[-1]))


def baum_welch(observations_list: list[np.ndarray],
               log_trans: np.ndarray,
               log_emit: np.ndarray,
               log_init: np.ndarray,
               max_iter: int = 100,
               tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Baum-Welch (EM) for parameter estimation with fixed transition matrix."""
    n_states = len(log_init)
    n_obs = log_emit.shape[1]
    ll_history = []

    for iteration in range(max_iter):
        init_acc = np.full(n_states, -np.inf)
        trans_acc = np.full((n_states, n_states), -np.inf)
        emit_acc = np.full((n_states, n_obs), -np.inf)
        total_ll = 0.0

        for obs in observations_list:
            T = len(obs)
            if T == 0:
                continue

            log_alpha = forward(log_trans, log_emit, log_init, obs)
            log_beta = backward(log_trans, log_emit, obs)
            ll = log_likelihood(log_alpha)
            total_ll += ll

            # Posterior gamma (vectorized)
            log_gamma = log_alpha + log_beta
            log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
            log_gamma_normed = log_gamma - log_norm

            # Accumulate initial state
            init_acc = np.logaddexp(init_acc, log_gamma_normed[0])

            # Accumulate transitions (xi) - vectorized over t
            # log_xi[t, i, j] = log_alpha[t,i] + log_trans[i,j] + log_emit[j, obs[t+1]] + log_beta[t+1,j] - ll
            log_emit_next = log_emit[:, obs[1:]]  # (n_states, T-1)
            log_xi = (log_alpha[:-1, :, np.newaxis]  # (T-1, n_states, 1)
                      + log_trans[np.newaxis, :, :]   # (1, n_states, n_states)
                      + log_emit_next.T[:, np.newaxis, :]  # (T-1, 1, n_states)
                      + log_beta[1:, np.newaxis, :]   # (T-1, 1, n_states)
                      - ll)
            # Sum over time: (n_states, n_states)
            trans_acc = np.logaddexp(trans_acc, logsumexp(log_xi, axis=0))

            # Accumulate emissions - vectorized
            for o in range(n_obs):
                mask = obs == o
                if np.any(mask):
                    contrib = logsumexp(log_gamma_normed[mask], axis=0)
                    emit_acc[:, o] = np.logaddexp(emit_acc[:, o], contrib)

        ll_history.append(total_ll)

        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step
        log_init = init_acc - logsumexp(init_acc)
        log_trans = trans_acc - logsumexp(trans_acc, axis=1, keepdims=True)
        log_emit = emit_acc - logsumexp(emit_acc, axis=1, keepdims=True)

    return log_trans, log_emit, log_init, ll_history


def baum_welch_distance(
    observations_list: list[np.ndarray],
    distances_list: list[np.ndarray],
    log_emit: np.ndarray,
    log_init: np.ndarray,
    lam: float = 50.0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray, list[float]]:
    """Baum-Welch with distance-dependent transitions.

    Learns lambda (characteristic length scale) for:
        P(stay | distance d) = exp(-d / lambda)
    """
    from .transitions import make_distance_log_transition_matrices

    n_states = len(log_init)
    n_obs = log_emit.shape[1]
    ll_history = []

    for iteration in range(max_iter):
        init_acc = np.full(n_states, -np.inf)
        emit_acc = np.full((n_states, n_obs), -np.inf)
        total_ll = 0.0

        for obs, distances in zip(observations_list, distances_list):
            T = len(obs)
            if T == 0:
                continue

            log_trans_seq = make_distance_log_transition_matrices(distances, lam)
            log_alpha = forward(log_trans_seq, log_emit, log_init, obs)
            log_beta = backward(log_trans_seq, log_emit, obs)
            ll = log_likelihood(log_alpha)
            total_ll += ll

            log_gamma = log_alpha + log_beta
            log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
            log_gamma_normed = log_gamma - log_norm

            init_acc = np.logaddexp(init_acc, log_gamma_normed[0])

            for o in range(n_obs):
                mask = obs == o
                if np.any(mask):
                    contrib = logsumexp(log_gamma_normed[mask], axis=0)
                    emit_acc[:, o] = np.logaddexp(emit_acc[:, o], contrib)

        ll_history.append(total_ll)
        print(f"  Iter {iteration+1}: LL={total_ll:.1f}, lambda={lam:.1f}")

        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step: lambda via grid search on subsample
        lam = _estimate_lambda(observations_list, distances_list, log_emit, log_init, lam, total_ll)

        # M-step: initial probs and emissions
        log_init = init_acc - logsumexp(init_acc)
        log_emit = emit_acc - logsumexp(emit_acc, axis=1, keepdims=True)

    return lam, log_emit, log_init, ll_history


def baum_welch_kmer(
    observations_list: list[np.ndarray],
    distances_list: list[np.ndarray],
    kmer_rates_list: list[np.ndarray],
    log_init: np.ndarray,
    lam: float = 50.0,
    open_enrichment: float = 5.0,
    p_meth_protected: float = 0.02,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> dict:
    """Baum-Welch with distance-dependent transitions and k-mer emissions.

    Learns: lambda, open_enrichment, p_meth_protected.

    Args:
        observations_list: list of binary observation arrays
        distances_list: list of inter-position distance arrays
        kmer_rates_list: list of per-position k-mer baseline rate arrays
        log_init: initial state probs
        lam, open_enrichment, p_meth_protected: initial parameter values

    Returns:
        dict with learned params and ll_history
    """
    from .transitions import make_distance_log_transition_matrices
    from .emissions import make_kmer_log_emission_seq

    n_states = len(log_init)
    ll_history = []

    for iteration in range(max_iter):
        # Sufficient statistics for emission M-step
        # For open_enrichment: we need E[meth | OPEN] and E[kmer_rate | OPEN]
        # weighted_meth_open = sum of gamma(t, OPEN) * obs(t)
        # weighted_rate_open = sum of gamma(t, OPEN) * kmer_rate(t)
        weighted_meth_open = 0.0
        weighted_rate_open = 0.0
        total_gamma_open = 0.0
        weighted_meth_prot = 0.0
        total_gamma_prot = 0.0
        init_acc = np.full(n_states, -np.inf)
        total_ll = 0.0

        for obs, distances, kmer_rates in zip(observations_list, distances_list, kmer_rates_list):
            T = len(obs)
            if T == 0:
                continue

            log_trans_seq = make_distance_log_transition_matrices(distances, lam)
            log_emit_seq = make_kmer_log_emission_seq(kmer_rates, open_enrichment, p_meth_protected)
            log_alpha = forward(log_trans_seq, log_emit_seq, log_init, obs)
            log_beta = backward(log_trans_seq, log_emit_seq, obs)
            ll = log_likelihood(log_alpha)
            total_ll += ll

            log_gamma = log_alpha + log_beta
            log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - log_norm)  # (T, 2)

            init_acc = np.logaddexp(init_acc, log_gamma[0] - log_norm[0].item())

            # Accumulate emission sufficient statistics
            g_open = gamma[:, 0]   # P(OPEN) at each position
            g_prot = gamma[:, 1]   # P(PROTECTED) at each position
            obs_float = obs.astype(np.float64)

            weighted_meth_open += np.dot(g_open, obs_float)
            weighted_rate_open += np.dot(g_open, kmer_rates)
            total_gamma_open += np.sum(g_open)
            weighted_meth_prot += np.dot(g_prot, obs_float)
            total_gamma_prot += np.sum(g_prot)

        ll_history.append(total_ll)
        print(f"  Iter {iteration+1}: LL={total_ll:.1f}, lam={lam:.1f}, "
              f"enrich={open_enrichment:.2f}, p_prot={p_meth_protected:.4f}")

        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step: open_enrichment
        # E[obs|OPEN] = open_enrichment * E[kmer_rate|OPEN]
        # => open_enrichment = E[obs|OPEN] / E[kmer_rate|OPEN]
        if weighted_rate_open > 0:
            new_enrich = weighted_meth_open / weighted_rate_open
            open_enrichment = np.clip(new_enrich, 1.0, 50.0)

        # M-step: p_meth_protected
        if total_gamma_prot > 0:
            p_meth_protected = np.clip(weighted_meth_prot / total_gamma_prot, 1e-6, 0.5)

        # M-step: lambda
        log_emit_current = make_kmer_log_emission_seq(
            kmer_rates_list[0], open_enrichment, p_meth_protected)  # dummy for signature
        lam = _estimate_lambda_kmer(
            observations_list, distances_list, kmer_rates_list,
            log_init, lam, total_ll, open_enrichment, p_meth_protected)

        # M-step: initial probs
        log_init = init_acc - logsumexp(init_acc)

    return {
        'lam': lam,
        'open_enrichment': open_enrichment,
        'p_meth_protected': p_meth_protected,
        'log_init': log_init,
        'll_history': ll_history,
    }


def _estimate_lambda_kmer(observations_list, distances_list, kmer_rates_list,
                          log_init, lam_current, current_ll,
                          open_enrichment, p_meth_protected, max_fibers=100):
    """Estimate lambda via grid search with k-mer emissions."""
    from .transitions import make_distance_log_transition_matrices
    from .emissions import make_kmer_log_emission_seq

    n = len(observations_list)
    if n > max_fibers:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_fibers, replace=False)
        obs_sub = [observations_list[i] for i in idx]
        dist_sub = [distances_list[i] for i in idx]
        rate_sub = [kmer_rates_list[i] for i in idx]
    else:
        obs_sub = observations_list
        dist_sub = distances_list
        rate_sub = kmer_rates_list

    def eval_ll(lam_try):
        ll = 0.0
        for obs, distances, kmer_rates in zip(obs_sub, dist_sub, rate_sub):
            if len(obs) == 0:
                continue
            log_trans_seq = make_distance_log_transition_matrices(distances, lam_try)
            log_emit_seq = make_kmer_log_emission_seq(kmer_rates, open_enrichment, p_meth_protected)
            log_alpha = forward(log_trans_seq, log_emit_seq, log_init, obs)
            ll += log_likelihood(log_alpha)
        return ll

    best_lam = lam_current
    best_ll = eval_ll(lam_current)

    for factor in [0.7, 0.85, 1.15, 1.3, 1.5]:
        lam_try = lam_current * factor
        if lam_try < 1.0 or lam_try > 5000.0:
            continue
        ll = eval_ll(lam_try)
        if ll > best_ll:
            best_ll = ll
            best_lam = lam_try

    return best_lam


def baum_welch_kmer_3state(
    observations_list: list[np.ndarray],
    distances_list: list[np.ndarray],
    kmer_rates_list: list[np.ndarray],
    log_init: np.ndarray,
    lam_nuc: float = 97.0,
    lam_tf: float = 15.0,
    p_enter_tf: float = 0.05,
    open_enrichment: float = 5.0,
    p_meth_nuc: float = 0.02,
    p_meth_tf: float = 0.02,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> dict:
    """Baum-Welch for 3-state HMM: OPEN / NUCLEOSOME / TF_BOUND.

    Learns: lam_nuc, lam_tf, p_enter_tf, open_enrichment, p_meth_nuc, p_meth_tf.

    Returns:
        dict with learned params and ll_history
    """
    from .transitions import make_distance_log_transition_matrices_3state
    from .emissions import make_kmer_log_emission_seq_3state

    n_states = 3
    ll_history = []

    for iteration in range(max_iter):
        # Sufficient statistics
        weighted_meth_open = 0.0
        weighted_rate_open = 0.0
        total_gamma_open = 0.0
        weighted_meth_nuc = 0.0
        total_gamma_nuc = 0.0
        weighted_meth_tf = 0.0
        total_gamma_tf = 0.0
        init_acc = np.full(n_states, -np.inf)
        total_ll = 0.0

        for obs, distances, kmer_rates in zip(observations_list, distances_list, kmer_rates_list):
            T = len(obs)
            if T == 0:
                continue

            log_trans_seq = make_distance_log_transition_matrices_3state(
                distances, lam_nuc, lam_tf, p_enter_tf)
            log_emit_seq = make_kmer_log_emission_seq_3state(
                kmer_rates, open_enrichment, p_meth_nuc, p_meth_tf)
            log_alpha = forward(log_trans_seq, log_emit_seq, log_init, obs)
            log_beta = backward(log_trans_seq, log_emit_seq, obs)
            ll = log_likelihood(log_alpha)
            total_ll += ll

            log_gamma = log_alpha + log_beta
            log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - log_norm)  # (T, 3)

            init_acc = np.logaddexp(init_acc, log_gamma[0] - log_norm[0].item())

            obs_float = obs.astype(np.float64)
            g_open = gamma[:, 0]
            g_nuc = gamma[:, 1]
            g_tf = gamma[:, 2]

            weighted_meth_open += np.dot(g_open, obs_float)
            weighted_rate_open += np.dot(g_open, kmer_rates)
            total_gamma_open += np.sum(g_open)
            weighted_meth_nuc += np.dot(g_nuc, obs_float)
            total_gamma_nuc += np.sum(g_nuc)
            weighted_meth_tf += np.dot(g_tf, obs_float)
            total_gamma_tf += np.sum(g_tf)

        ll_history.append(total_ll)
        print(f"  Iter {iteration+1}: LL={total_ll:.1f}, lam_nuc={lam_nuc:.1f}, "
              f"lam_tf={lam_tf:.1f}, p_enter_tf={p_enter_tf:.4f}, "
              f"enrich={open_enrichment:.2f}, p_nuc={p_meth_nuc:.4f}, p_tf={p_meth_tf:.4f}")

        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step: open_enrichment
        if weighted_rate_open > 0:
            open_enrichment = np.clip(weighted_meth_open / weighted_rate_open, 1.0, 50.0)

        # M-step: p_meth_nuc
        if total_gamma_nuc > 0:
            p_meth_nuc = np.clip(weighted_meth_nuc / total_gamma_nuc, 1e-6, 0.5)

        # M-step: p_meth_tf
        if total_gamma_tf > 0:
            p_meth_tf = np.clip(weighted_meth_tf / total_gamma_tf, 1e-6, 0.5)

        # M-step: transition parameters via grid search
        lam_nuc, lam_tf, p_enter_tf = _estimate_params_3state(
            observations_list, distances_list, kmer_rates_list,
            log_init, lam_nuc, lam_tf, p_enter_tf,
            open_enrichment, p_meth_nuc, p_meth_tf)

        # M-step: initial probs
        log_init = init_acc - logsumexp(init_acc)

    return {
        'lam_nuc': lam_nuc,
        'lam_tf': lam_tf,
        'p_enter_tf': p_enter_tf,
        'open_enrichment': open_enrichment,
        'p_meth_nuc': p_meth_nuc,
        'p_meth_tf': p_meth_tf,
        'log_init': log_init,
        'll_history': ll_history,
    }


def _estimate_params_3state(observations_list, distances_list, kmer_rates_list,
                             log_init, lam_nuc, lam_tf, p_enter_tf,
                             open_enrichment, p_meth_nuc, p_meth_tf,
                             max_fibers=100):
    """Estimate lam_nuc, lam_tf, p_enter_tf via alternating 1D grid search."""
    from .transitions import make_distance_log_transition_matrices_3state
    from .emissions import make_kmer_log_emission_seq_3state

    n = len(observations_list)
    if n > max_fibers:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_fibers, replace=False)
        obs_sub = [observations_list[i] for i in idx]
        dist_sub = [distances_list[i] for i in idx]
        rate_sub = [kmer_rates_list[i] for i in idx]
    else:
        obs_sub = observations_list
        dist_sub = distances_list
        rate_sub = kmer_rates_list

    def eval_ll(ln, lt, pet):
        ll = 0.0
        for obs, distances, kmer_rates in zip(obs_sub, dist_sub, rate_sub):
            if len(obs) == 0:
                continue
            log_trans_seq = make_distance_log_transition_matrices_3state(distances, ln, lt, pet)
            log_emit_seq = make_kmer_log_emission_seq_3state(
                kmer_rates, open_enrichment, p_meth_nuc, p_meth_tf)
            log_alpha = forward(log_trans_seq, log_emit_seq, log_init, obs)
            ll += log_likelihood(log_alpha)
        return ll

    # Grid search lam_nuc (nucleosome dwell: 30-500bp)
    best_lam_nuc = lam_nuc
    best_ll = eval_ll(lam_nuc, lam_tf, p_enter_tf)
    for factor in [0.8, 0.9, 0.95, 1.05, 1.1, 1.2]:
        cand = lam_nuc * factor
        if cand < 30.0 or cand > 500.0:
            continue
        ll = eval_ll(cand, lam_tf, p_enter_tf)
        if ll > best_ll:
            best_ll = ll
            best_lam_nuc = cand
    lam_nuc = best_lam_nuc

    # Grid search lam_tf (TF footprint dwell: 3-40bp, must be < lam_nuc)
    # Fine grid over absolute values in the TF footprint range
    best_lam_tf = lam_tf
    best_ll = eval_ll(lam_nuc, lam_tf, p_enter_tf)
    tf_candidates = [3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 35, 40]
    for cand in tf_candidates:
        if cand >= lam_nuc:
            continue
        ll = eval_ll(lam_nuc, cand, p_enter_tf)
        if ll > best_ll:
            best_ll = ll
            best_lam_tf = cand
    lam_tf = best_lam_tf

    # Grid search p_enter_tf (fine grid, low values expected)
    best_pet = p_enter_tf
    best_ll = eval_ll(lam_nuc, lam_tf, p_enter_tf)
    for cand in [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]:
        ll = eval_ll(lam_nuc, lam_tf, cand)
        if ll > best_ll:
            best_ll = ll
            best_pet = cand
    p_enter_tf = best_pet

    return lam_nuc, lam_tf, p_enter_tf


def baum_welch_kmer_4state(
    observations_list: list[np.ndarray],
    distances_list: list[np.ndarray],
    kmer_rates_list: list[np.ndarray],
    log_init: np.ndarray,
    lam_nuc: float = 147.0,
    lam_linker: float = 15.0,
    lam_open: float = 100.0,
    lam_tf: float = 20.0,
    p_nuc_to_linker: float = 0.7,
    p_open_to_tf: float = 0.05,
    open_enrichment: float = 5.0,
    linker_enrichment: float = 3.0,
    p_meth_nuc: float = 0.02,
    p_meth_tf: float = 0.02,
    max_iter: int = 100,
    tol: float = 1e-4,
    e_step_max_fibers: int = 0,
    fix_lambdas: bool = False,
    max_linker_ratio: float = None,
    fix_linker_enrichment: bool = False,
) -> dict:
    """Baum-Welch for 4-state HMM: OPEN / NUCLEOSOME / LINKER / TF_BOUND.

    All lambdas can be FIXED (set fix_lambdas=True) when segment lengths are
    known from biology. Learns: open_enrichment, linker_enrichment,
    p_nuc_to_linker, p_open_to_tf, p_meth_nuc, p_meth_tf.

    Args:
        linker_enrichment: enrichment factor for LINKER state (lower than OPEN).
        fix_lambdas: if True, all lambdas are fixed and only mixing probs are searched.
        e_step_max_fibers: if > 0, subsample this many fibers for E-step.
        max_linker_ratio: if set, cap linker_enrichment <= open_enrichment * ratio.
            Prevents LINKER from collapsing to OPEN emissions.
        fix_linker_enrichment: if True, linker_enrichment is not updated in M-step.

    Returns:
        dict with learned params and ll_history
    """
    from .transitions import make_distance_log_transition_matrices_4state
    from .emissions import make_kmer_log_emission_seq_4state

    n_states = 4
    ll_history = []
    n_fibers = len(observations_list)

    for iteration in range(max_iter):
        # Subsample fibers for E-step if requested
        if e_step_max_fibers > 0 and n_fibers > e_step_max_fibers:
            rng = np.random.default_rng(42 + iteration)
            idx = rng.choice(n_fibers, e_step_max_fibers, replace=False)
            obs_iter = [observations_list[i] for i in idx]
            dist_iter = [distances_list[i] for i in idx]
            rate_iter = [kmer_rates_list[i] for i in idx]
        else:
            obs_iter = observations_list
            dist_iter = distances_list
            rate_iter = kmer_rates_list

        # Sufficient statistics for emissions
        weighted_meth_open = 0.0
        weighted_rate_open = 0.0
        total_gamma_open = 0.0
        weighted_meth_nuc = 0.0
        total_gamma_nuc = 0.0
        # LINKER shares OPEN emission, accumulate separately for diagnostics
        weighted_meth_linker = 0.0
        weighted_rate_linker = 0.0
        total_gamma_linker = 0.0
        weighted_meth_tf = 0.0
        total_gamma_tf = 0.0
        init_acc = np.full(n_states, -np.inf)
        total_ll = 0.0

        for obs, distances, kmer_rates in zip(obs_iter, dist_iter, rate_iter):
            T = len(obs)
            if T == 0:
                continue

            log_trans_seq = make_distance_log_transition_matrices_4state(
                distances, lam_nuc, lam_linker, lam_open, lam_tf,
                p_nuc_to_linker, p_open_to_tf)
            log_emit_seq = make_kmer_log_emission_seq_4state(
                kmer_rates, open_enrichment, p_meth_nuc, p_meth_tf,
                linker_enrichment=linker_enrichment)
            log_alpha = forward(log_trans_seq, log_emit_seq, log_init, obs)
            log_beta = backward(log_trans_seq, log_emit_seq, obs)
            ll = log_likelihood(log_alpha)
            total_ll += ll

            log_gamma = log_alpha + log_beta
            log_norm = logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - log_norm)  # (T, 4)

            init_acc = np.logaddexp(init_acc, log_gamma[0] - log_norm[0].item())

            obs_float = obs.astype(np.float64)

            weighted_meth_open += np.dot(gamma[:, 0], obs_float)
            weighted_rate_open += np.dot(gamma[:, 0], kmer_rates)
            total_gamma_open += np.sum(gamma[:, 0])

            weighted_meth_nuc += np.dot(gamma[:, 1], obs_float)
            total_gamma_nuc += np.sum(gamma[:, 1])

            weighted_meth_linker += np.dot(gamma[:, 2], obs_float)
            weighted_rate_linker += np.dot(gamma[:, 2], kmer_rates)
            total_gamma_linker += np.sum(gamma[:, 2])

            weighted_meth_tf += np.dot(gamma[:, 3], obs_float)
            total_gamma_tf += np.sum(gamma[:, 3])

        ll_history.append(total_ll)
        print(f"  Iter {iteration+1}: LL={total_ll:.1f}, "
              f"lam_o={lam_open:.1f}, lam_l={lam_linker:.1f}, lam_tf={lam_tf:.1f}, "
              f"p_n2l={p_nuc_to_linker:.3f}, p_o2tf={p_open_to_tf:.4f}, "
              f"e_open={open_enrichment:.2f}, e_link={linker_enrichment:.2f}, "
              f"p_nuc={p_meth_nuc:.4f}, p_tf={p_meth_tf:.4f}")

        if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
            break

        # M-step: open_enrichment (from OPEN only — highest methylation)
        if weighted_rate_open > 0:
            open_enrichment = np.clip(weighted_meth_open / weighted_rate_open, 1.0, 50.0)

        # M-step: linker_enrichment (from LINKER only — moderate methylation)
        if not fix_linker_enrichment and weighted_rate_linker > 0:
            upper = open_enrichment
            if max_linker_ratio is not None:
                upper = open_enrichment * max_linker_ratio
            linker_enrichment = np.clip(weighted_meth_linker / weighted_rate_linker, 0.5, upper)

        # M-step: p_meth_nuc
        if total_gamma_nuc > 0:
            p_meth_nuc = np.clip(weighted_meth_nuc / total_gamma_nuc, 1e-6, 0.5)

        # M-step: p_meth_tf
        if total_gamma_tf > 0:
            p_meth_tf = np.clip(weighted_meth_tf / total_gamma_tf, 1e-6, 0.5)

        # M-step: transition parameters via grid search
        if fix_lambdas:
            # Only search mixing probabilities
            p_nuc_to_linker, p_open_to_tf = \
                _estimate_mixing_probs_4state(
                    observations_list, distances_list, kmer_rates_list,
                    log_init, lam_nuc, lam_linker, lam_open, lam_tf,
                    p_nuc_to_linker, p_open_to_tf,
                    open_enrichment, linker_enrichment, p_meth_nuc, p_meth_tf)
        else:
            lam_linker, lam_open, lam_tf, p_nuc_to_linker, p_open_to_tf = \
                _estimate_params_4state(
                    observations_list, distances_list, kmer_rates_list,
                    log_init, lam_nuc, lam_linker, lam_open, lam_tf,
                    p_nuc_to_linker, p_open_to_tf,
                    open_enrichment, p_meth_nuc, p_meth_tf,
                    linker_enrichment=linker_enrichment)

        # M-step: initial probs
        log_init = init_acc - logsumexp(init_acc)

    return {
        'lam_nuc': lam_nuc,
        'lam_linker': lam_linker,
        'lam_open': lam_open,
        'lam_tf': lam_tf,
        'p_nuc_to_linker': p_nuc_to_linker,
        'p_open_to_tf': p_open_to_tf,
        'open_enrichment': open_enrichment,
        'linker_enrichment': linker_enrichment,
        'p_meth_nuc': p_meth_nuc,
        'p_meth_tf': p_meth_tf,
        'log_init': log_init,
        'll_history': ll_history,
    }


def _estimate_mixing_probs_4state(observations_list, distances_list, kmer_rates_list,
                                    log_init, lam_nuc, lam_linker, lam_open, lam_tf,
                                    p_nuc_to_linker, p_open_to_tf,
                                    open_enrichment, linker_enrichment, p_meth_nuc, p_meth_tf,
                                    max_fibers=100):
    """Estimate only p_nuc_to_linker and p_open_to_tf (all lambdas fixed)."""
    from .transitions import make_distance_log_transition_matrices_4state
    from .emissions import make_kmer_log_emission_seq_4state

    n = len(observations_list)
    if n > max_fibers:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_fibers, replace=False)
        obs_sub = [observations_list[i] for i in idx]
        dist_sub = [distances_list[i] for i in idx]
        rate_sub = [kmer_rates_list[i] for i in idx]
    else:
        obs_sub = observations_list
        dist_sub = distances_list
        rate_sub = kmer_rates_list

    def eval_ll(p_n2l, p_o2tf):
        ll = 0.0
        for obs, distances, kmer_rates in zip(obs_sub, dist_sub, rate_sub):
            if len(obs) == 0:
                continue
            log_trans = make_distance_log_transition_matrices_4state(
                distances, lam_nuc, lam_linker, lam_open, lam_tf, p_n2l, p_o2tf)
            log_emit = make_kmer_log_emission_seq_4state(
                kmer_rates, open_enrichment, p_meth_nuc, p_meth_tf,
                linker_enrichment=linker_enrichment)
            log_alpha = forward(log_trans, log_emit, log_init, obs)
            ll += log_likelihood(log_alpha)
        return ll

    best_ll = eval_ll(p_nuc_to_linker, p_open_to_tf)

    # Grid search p_nuc_to_linker
    best_p_n2l = p_nuc_to_linker
    for cand in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        ll = eval_ll(cand, p_open_to_tf)
        if ll > best_ll:
            best_ll = ll
            best_p_n2l = cand
    p_nuc_to_linker = best_p_n2l

    # Grid search p_open_to_tf
    best_p_o2tf = p_open_to_tf
    for cand in [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]:
        ll = eval_ll(p_nuc_to_linker, cand)
        if ll > best_ll:
            best_ll = ll
            best_p_o2tf = cand
    p_open_to_tf = best_p_o2tf

    return p_nuc_to_linker, p_open_to_tf


def _estimate_params_4state(observations_list, distances_list, kmer_rates_list,
                             log_init, lam_nuc, lam_linker, lam_open, lam_tf,
                             p_nuc_to_linker, p_open_to_tf,
                             open_enrichment, p_meth_nuc, p_meth_tf,
                             max_fibers=100, linker_enrichment=None):
    """Estimate transition params for 4-state model. lam_nuc is FIXED."""
    from .transitions import make_distance_log_transition_matrices_4state
    from .emissions import make_kmer_log_emission_seq_4state

    if linker_enrichment is None:
        linker_enrichment = open_enrichment

    n = len(observations_list)
    if n > max_fibers:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_fibers, replace=False)
        obs_sub = [observations_list[i] for i in idx]
        dist_sub = [distances_list[i] for i in idx]
        rate_sub = [kmer_rates_list[i] for i in idx]
    else:
        obs_sub = observations_list
        dist_sub = distances_list
        rate_sub = kmer_rates_list

    def eval_ll(l_link, l_open, l_tf, p_n2l, p_o2tf):
        ll = 0.0
        for obs, distances, kmer_rates in zip(obs_sub, dist_sub, rate_sub):
            if len(obs) == 0:
                continue
            log_trans = make_distance_log_transition_matrices_4state(
                distances, lam_nuc, l_link, l_open, l_tf, p_n2l, p_o2tf)
            log_emit = make_kmer_log_emission_seq_4state(
                kmer_rates, open_enrichment, p_meth_nuc, p_meth_tf,
                linker_enrichment=linker_enrichment)
            log_alpha = forward(log_trans, log_emit, log_init, obs)
            ll += log_likelihood(log_alpha)
        return ll

    best_ll = eval_ll(lam_linker, lam_open, lam_tf, p_nuc_to_linker, p_open_to_tf)

    # Grid search lam_open (30-300bp)
    best_lam_open = lam_open
    for factor in [0.85, 0.9, 0.95, 1.05, 1.1, 1.15]:
        cand = lam_open * factor
        if cand < 30.0 or cand > 300.0:
            continue
        ll = eval_ll(lam_linker, cand, lam_tf, p_nuc_to_linker, p_open_to_tf)
        if ll > best_ll:
            best_ll = ll
            best_lam_open = cand
    lam_open = best_lam_open

    # Grid search lam_linker (absolute values, 5-50bp, must be < lam_nuc)
    best_lam_linker = lam_linker
    for cand in [5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50]:
        if cand >= lam_nuc:
            continue
        ll = eval_ll(cand, lam_open, lam_tf, p_nuc_to_linker, p_open_to_tf)
        if ll > best_ll:
            best_ll = ll
            best_lam_linker = cand
    lam_linker = best_lam_linker

    # Grid search lam_tf (absolute values, 3-40bp, must be < lam_open)
    best_lam_tf = lam_tf
    for cand in [3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 35, 40]:
        if cand >= lam_open:
            continue
        ll = eval_ll(lam_linker, lam_open, cand, p_nuc_to_linker, p_open_to_tf)
        if ll > best_ll:
            best_ll = ll
            best_lam_tf = cand
    lam_tf = best_lam_tf

    # Grid search p_nuc_to_linker
    best_p_n2l = p_nuc_to_linker
    for cand in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        ll = eval_ll(lam_linker, lam_open, lam_tf, cand, p_open_to_tf)
        if ll > best_ll:
            best_ll = ll
            best_p_n2l = cand
    p_nuc_to_linker = best_p_n2l

    # Grid search p_open_to_tf
    best_p_o2tf = p_open_to_tf
    for cand in [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]:
        ll = eval_ll(lam_linker, lam_open, lam_tf, p_nuc_to_linker, cand)
        if ll > best_ll:
            best_ll = ll
            best_p_o2tf = cand
    p_open_to_tf = best_p_o2tf

    return lam_linker, lam_open, lam_tf, p_nuc_to_linker, p_open_to_tf


def _estimate_lambda(observations_list, distances_list, log_emit, log_init, lam_current, current_ll, max_fibers=100):
    """Estimate lambda by evaluating candidates on a subsample of fibers."""
    from .transitions import make_distance_log_transition_matrices

    n = len(observations_list)
    if n > max_fibers:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_fibers, replace=False)
        obs_sub = [observations_list[i] for i in idx]
        dist_sub = [distances_list[i] for i in idx]
    else:
        obs_sub = observations_list
        dist_sub = distances_list

    def eval_ll(lam_try):
        ll = 0.0
        for obs, distances in zip(obs_sub, dist_sub):
            if len(obs) == 0:
                continue
            log_trans_seq = make_distance_log_transition_matrices(distances, lam_try)
            log_alpha = forward(log_trans_seq, log_emit, log_init, obs)
            ll += log_likelihood(log_alpha)
        return ll

    best_lam = lam_current
    best_ll = eval_ll(lam_current)

    for factor in [0.7, 0.85, 1.15, 1.3, 1.5]:
        lam_try = lam_current * factor
        if lam_try < 1.0 or lam_try > 5000.0:
            continue
        ll = eval_ll(lam_try)
        if ll > best_ll:
            best_ll = ll
            best_lam = lam_try

    return best_lam
