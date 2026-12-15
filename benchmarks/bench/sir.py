"""Discrete-time SIR on an undirected network, and the multi-group mean field.

Model (one time step):
  1. every node infectious at the start of the step tries each neighbour that
     is susceptible at the start of the step, succeeding with probability beta;
  2. every node infectious at the start of the step then recovers with
     probability gamma.
Newly infected nodes become infectious from the next step.

A node is therefore infectious for k >= 1 steps with P(k) = (1-gamma)^(k-1) gamma,
and the probability that it transmits across a given edge before recovering
(the transmissibility) is

    T = 1 - E[(1-beta)^k] = 1 - gamma (1-beta) / (1 - (1-gamma)(1-beta)).

Attack rates in large locally tree-like networks depend on the infectious
period only through T (Kenah & Robins 2007, in-component argument), which is
what the validation tests check.
"""

import numpy as np
from numba import njit


def transmissibility(beta, gamma):
    assert 0 < beta <= 1 and 0 < gamma <= 1
    x = 1.0 - beta
    return 1.0 - gamma * x / (1.0 - (1.0 - gamma) * x)


def beta_for_transmissibility(T, gamma):
    """Inverse of `transmissibility` in beta (closed form)."""
    assert 0 < T < 1 and 0 < gamma <= 1
    x = (1.0 - T) / (gamma + (1.0 - T) * (1.0 - gamma))
    beta = 1.0 - x
    assert 0 < beta <= 1, f"T={T} unreachable with gamma={gamma}"
    return beta


def configuration_threshold(degrees):
    """Bond-percolation threshold T_c = <k> / (<k^2> - <k>) of a configuration
    model with this degree sequence. Used only as a scale for T."""
    k = np.asarray(degrees, dtype=float)
    return k.mean() / ((k ** 2).mean() - k.mean())


def to_csr(graph):
    N = graph.number_of_nodes()
    assert sorted(graph.nodes()) == list(range(N))
    e = np.array(graph.edges(), dtype=np.int64).reshape(-1, 2)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(src, kind='stable')
    indptr = np.zeros(N + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(src, minlength=N))
    return indptr, dst[order].astype(np.int64)


@njit(cache=True)
def _sir_once(indptr, indices, seeds, beta, gamma, max_steps, prevalence):
    N = indptr.shape[0] - 1
    state = np.zeros(N, dtype=np.int8)          # 0 S, 1 I, 2 R
    infectious = np.empty(N, dtype=np.int64)
    n_inf = 0
    for s in seeds:
        if state[s] == 0:
            state[s] = 1
            infectious[n_inf] = s
            n_inf += 1
    new = np.empty(N, dtype=np.int64)
    step = 0
    prevalence[0] = n_inf
    while n_inf > 0:
        if step >= max_steps:
            return state, -1
        n_new = 0
        # transmission: only nodes susceptible at the start of the step
        for i in range(n_inf):
            u = infectious[i]
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if state[v] == 0 and np.random.random() < beta:
                    state[v] = 3                # infected this step
                    new[n_new] = v
                    n_new += 1
        # recovery of those infectious at the start of the step
        kept = 0
        for i in range(n_inf):
            u = infectious[i]
            if np.random.random() < gamma:
                state[u] = 2
            else:
                infectious[kept] = u
                kept += 1
        for i in range(n_new):
            v = new[i]
            state[v] = 1
            infectious[kept] = v
            kept += 1
        n_inf = kept
        step += 1
        prevalence[step] = n_inf
    return state, step


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)


def simulate(graph, group, n_groups, beta, gamma, initial_infected, runs, max_steps, seed):
    """Run `runs` independent epidemics; return per-run outcomes.

    Returns a dict of arrays:
      final_size   (runs,)            fraction of N ever infected
      peak_prev    (runs,)            maximum fraction infectious
      peak_time    (runs,)            step of the peak
      duration     (runs,)            steps until no one is infectious
      attack_by_group (runs, n_groups) fraction of each group ever infected
    """
    indptr, indices = to_csr(graph)
    N = len(indptr) - 1
    assert group.shape == (N,)
    rng = np.random.default_rng(seed)
    _seed_numba(int(rng.integers(2 ** 31 - 1)))
    sizes = np.bincount(group, minlength=n_groups)
    out = {k: np.empty(runs) for k in ('final_size', 'peak_prev', 'peak_time', 'duration')}
    out['attack_by_group'] = np.empty((runs, n_groups))
    prevalence = np.zeros(max_steps + 1, dtype=np.int64)
    for r in range(runs):
        seeds = rng.choice(N, size=initial_infected, replace=False).astype(np.int64)
        prevalence[:] = 0
        state, steps = _sir_once(indptr, indices, seeds, beta, gamma, max_steps, prevalence)
        if steps < 0:
            raise RuntimeError(f"epidemic still running after max_steps={max_steps}")
        ever = state == 2
        assert not (state == 1).any()
        out['final_size'][r] = ever.mean()
        out['peak_prev'][r] = prevalence[:steps + 1].max() / N
        out['peak_time'][r] = int(np.argmax(prevalence[:steps + 1]))
        out['duration'][r] = steps
        with np.errstate(invalid='ignore', divide='ignore'):
            out['attack_by_group'][r] = np.bincount(group[ever], minlength=n_groups) / sizes
    return out


def meanfield_attack_rates(sizes, B, T, tol=1e-12, max_iter=100_000):
    """Multi-group final-size relation for an SBM-like network with Poisson
    degrees:  z_g = 1 - exp(-T * sum_h K[g, h] z_h),  K[g, h] = B[g, h] / n_g
    (mean number of contacts a g-person has in group h).

    Returns the non-trivial solution by fixed-point iteration from z = 1
    (all zeros if below threshold).
    """
    sizes = np.asarray(sizes, dtype=float)
    K = B / sizes[:, None]
    z = np.ones(len(sizes))
    for _ in range(max_iter):
        z_new = 1.0 - np.exp(-T * K @ z)
        if np.max(np.abs(z_new - z)) < tol:
            return z_new
        z = z_new
    raise RuntimeError("mean-field final size did not converge")


# --------------------------------------------------------------------------
# per-edge transmission probability (multiplex with layer-specific beta)
# --------------------------------------------------------------------------

def to_csr_weighted(N, edges, beta):
    """CSR adjacency with a per-edge transmission probability.

    edges: (M, 2) undirected edges, each listed once; beta: (M,) in (0, 1].
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    beta = np.asarray(beta, dtype=np.float64)
    assert beta.shape == (len(edges),) and (beta > 0).all() and (beta <= 1).all()
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    w = np.concatenate([beta, beta])
    order = np.argsort(src, kind='stable')
    indptr = np.zeros(N + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(src, minlength=N))
    return indptr, dst[order].astype(np.int64), w[order]


def multiplex_edge_betas(layers, beta_by_layer):
    """Union edges with beta = 1 - prod_L (1 - beta_L) over the layers that
    contain the edge (independent chances of transmission per setting)."""
    keep = {}
    for L, g in layers.items():
        b = beta_by_layer[L]
        for u, v in g.edges():
            key = (u, v) if u < v else (v, u)
            keep[key] = 1.0 - (1.0 - keep.get(key, 0.0)) * (1.0 - b)
    edges = np.array(list(keep.keys()), dtype=np.int64).reshape(-1, 2)
    return edges, np.array(list(keep.values()))


@njit(cache=True)
def _sir_once_weighted(indptr, indices, weights, seeds, gamma, max_steps, prevalence):
    # identical to _sir_once except that edge p transmits with weights[p]
    N = indptr.shape[0] - 1
    state = np.zeros(N, dtype=np.int8)
    infectious = np.empty(N, dtype=np.int64)
    n_inf = 0
    for s in seeds:
        if state[s] == 0:
            state[s] = 1
            infectious[n_inf] = s
            n_inf += 1
    new = np.empty(N, dtype=np.int64)
    step = 0
    prevalence[0] = n_inf
    while n_inf > 0:
        if step >= max_steps:
            return state, -1
        n_new = 0
        for i in range(n_inf):
            u = infectious[i]
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if state[v] == 0 and np.random.random() < weights[p]:
                    state[v] = 3
                    new[n_new] = v
                    n_new += 1
        kept = 0
        for i in range(n_inf):
            u = infectious[i]
            if np.random.random() < gamma:
                state[u] = 2
            else:
                infectious[kept] = u
                kept += 1
        for i in range(n_new):
            v = new[i]
            state[v] = 1
            infectious[kept] = v
            kept += 1
        n_inf = kept
        step += 1
        prevalence[step] = n_inf
    return state, step


def simulate_weighted(N, edges, edge_beta, group, n_groups, gamma, initial_infected, runs,
                      max_steps, seed):
    """As `simulate`, but with a transmission probability per edge."""
    indptr, indices, weights = to_csr_weighted(N, edges, edge_beta)
    assert group.shape == (N,)
    rng = np.random.default_rng(seed)
    _seed_numba(int(rng.integers(2 ** 31 - 1)))
    sizes = np.bincount(group, minlength=n_groups)
    out = {k: np.empty(runs) for k in ('final_size', 'peak_prev', 'peak_time', 'duration')}
    out['attack_by_group'] = np.empty((runs, n_groups))
    prevalence = np.zeros(max_steps + 1, dtype=np.int64)
    for r in range(runs):
        seeds = rng.choice(N, size=initial_infected, replace=False).astype(np.int64)
        prevalence[:] = 0
        state, steps = _sir_once_weighted(indptr, indices, weights, seeds, gamma, max_steps,
                                          prevalence)
        if steps < 0:
            raise RuntimeError(f"epidemic still running after max_steps={max_steps}")
        ever = state == 2
        out['final_size'][r] = ever.mean()
        out['peak_prev'][r] = prevalence[:steps + 1].max() / N
        out['peak_time'][r] = int(np.argmax(prevalence[:steps + 1]))
        out['duration'][r] = steps
        with np.errstate(invalid='ignore', divide='ignore'):
            out['attack_by_group'][r] = np.bincount(group[ever], minlength=n_groups) / sizes
    return out
