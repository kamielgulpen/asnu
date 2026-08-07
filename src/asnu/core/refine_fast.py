"""Refinement under a choice of objective.

`achieved` counts the edges that fully_connect_communities=True actually
creates: sum_c n_g(c)*n_h(c) off-diagonal, sum_c n_g(c)*(n_g(c)-1) on the
diagonal (community.py:323 uses `src != dst`).

    LOSS_L1      sum |A - B|                     (original)
    LOSS_L2      sum (A - B)^2
    LOSS_REL1    sum |A - B| / max(B,1)          scale-free, linear
    LOSS_REL2    sum ((A - B) / max(B,1))^2      scale-free, quadratic
    LOSS_LOG2    sum (log(1+A) - log(1+B))^2     scale-free, symmetric in ratio

Why this matters here: the budget spans ~1500x (median 200, max 3e5). L1
weights a unit of error identically everywhere, so it is indifferent between
closing one heavy pair and 300k light ones. L2 weights by the size of the
error, so heavy pairs dominate. The relative forms weight by error *relative
to demand*, so a pair wanting 200 and a pair wanting 300,000 get comparable
say.

All variants report the true sum|A-B| at the end so runs stay comparable.
"""

import numpy as np
from numba import njit

LOSS_L1, LOSS_L2, LOSS_REL1, LOSS_REL2, LOSS_LOG2 = 0, 1, 2, 3, 4
NAMES = {
    LOSS_L1: "L1",
    LOSS_L2: "L2",
    LOSS_REL1: "rel-L1",
    LOSS_REL2: "rel-L2",
    LOSS_LOG2: "log-L2",
}


@njit(cache=True)
def _cost(a, b, kind):
    if kind == 0:
        return float(abs(a - b))
    if kind == 1:
        d = float(a - b)
        return d * d
    if kind == 2:
        den = b if b > 1 else 1
        return abs(a - b) / float(den)
    if kind == 3:
        den = b if b > 1 else 1
        d = (a - b) / float(den)
        return d * d
    la = np.log(1.0 + a)
    lb = np.log(1.0 + b)
    d = la - lb
    return d * d


@njit(cache=True)
def _loop(
    current,
    groups,
    budget,
    comp,
    achieved,
    sizes,
    n_communities,
    n_groups,
    n_iterations,
    kind,
    seed,
    size_weight,
    target_total,
    spread_weight,
    target_size,
    count_weight,
    size_targets,
    hist,
):
    np.random.seed(seed)
    n = current.shape[0]
    d = np.zeros(n_groups, dtype=np.int64)
    n_acc = 0
    # S = sum_c t_c(t_c - 1) = sum_gh A_gh: the total number of edges
    # fully_connect_communities will create. Left free, the refiner drifts
    # above target because unbalancing sizes raises S and buys per-pair
    # accuracy. size_weight prices that drift directly.
    S = 0
    for c in range(n_communities):
        S += sizes[c] * (sizes[c] - 1)
    for _it in range(n_iterations):
        i = np.random.randint(0, n)
        g = groups[i]
        c_old = current[i]
        c_new = np.random.randint(0, n_communities)
        if c_old == c_new:
            continue
        delta = 0.0
        for h in range(n_groups):
            if h == g:
                dv = 2 * (comp[c_new, g] - comp[c_old, g] + 1)
            else:
                dv = comp[c_new, h] - comp[c_old, h]
            d[h] = dv
            if dv == 0:
                continue
            a = achieved[g, h]
            delta += _cost(a + dv, budget[g, h], kind) - _cost(a, budget[g, h], kind)
            if h != g:
                delta += _cost(a + dv, budget[h, g], kind) - _cost(a, budget[h, g], kind)
        # known community-size counts: moving a node shifts the size
        # histogram in at most four bins (t_old, t_old-1, t_new, t_new+1).
        # Only sizes with size_targets >= 0 are constrained; the rest float.
        dCount = 0.0
        if count_weight > 0.0:
            b0 = sizes[c_old]
            b1 = sizes[c_old] - 1
            b2 = sizes[c_new]
            b3 = sizes[c_new] + 1
            for q in range(4):
                if q == 0:
                    b = b0
                    dv2 = -1
                elif q == 1:
                    b = b1
                    dv2 = 1
                elif q == 2:
                    b = b2
                    dv2 = -1
                else:
                    b = b3
                    dv2 = 1
                # fold in any earlier bin equal to this one, then skip dupes
                seen = False
                net = dv2
                for w in range(4):
                    if w == q:
                        continue
                    if w == 0:
                        bw = b0
                        dw = -1
                    elif w == 1:
                        bw = b1
                        dw = 1
                    elif w == 2:
                        bw = b2
                        dw = -1
                    else:
                        bw = b3
                        dw = 1
                    if bw == b:
                        if w < q:
                            seen = True
                        else:
                            net += dw
                if seen or net == 0:
                    continue
                if b < 0 or b >= size_targets.shape[0]:
                    continue
                tgt = size_targets[b]
                if tgt < 0:
                    continue
                o = hist[b] - tgt
                nw = hist[b] + net - tgt
                dCount += abs(nw) - abs(o)
            delta += count_weight * dCount

        dS = 2 * (sizes[c_new] - sizes[c_old] + 1)
        if size_weight > 0.0:
            o = S - target_total
            nw = S + dS - target_total
            delta += size_weight * (abs(nw) - abs(o))
        if spread_weight > 0.0:
            # sum_c |t_c - target_size|. NOT equivalent to the size_weight
            # term: a SQUARED size penalty expands to sum t^2 - 2*tau*N +
            # C*tau^2, i.e. the same quantity size_weight already controls.
            # Only an L1 form shapes the spread independently.
            to = sizes[c_old]
            tn = sizes[c_new]
            delta += spread_weight * (
                (abs(to - 1 - target_size) - abs(to - target_size))
                + (abs(tn + 1 - target_size) - abs(tn - target_size))
            )
        if delta >= 0.0:
            continue
        for h in range(n_groups):
            dv = d[h]
            if dv == 0:
                continue
            if h == g:
                achieved[g, g] += dv
            else:
                achieved[g, h] += dv
                achieved[h, g] += dv
        if count_weight > 0.0:
            if sizes[c_old] < hist.shape[0]:
                hist[sizes[c_old]] -= 1
            if sizes[c_old] - 1 >= 0:
                hist[sizes[c_old] - 1] += 1
            if sizes[c_new] < hist.shape[0]:
                hist[sizes[c_new]] -= 1
            if sizes[c_new] + 1 < hist.shape[0]:
                hist[sizes[c_new] + 1] += 1
        comp[c_old, g] -= 1
        comp[c_new, g] += 1
        sizes[c_old] -= 1
        sizes[c_new] += 1
        current[i] = c_new
        S += dS
        n_acc += 1
    return n_acc


def refine_loss(
    assignments,
    node_groups,
    budget,
    n_groups,
    n_communities,
    n_iterations,
    loss_goal=0.0,
    _unused=1,
    seed=42,
    kind=LOSS_L1,
    size_weight=0.0,
    target_total=None,
    spread_weight=0.0,
    target_size=None,
    size_counts=None,
    count_weight=0.0,
):
    """Refine a partition under the chosen objective.

    size_weight > 0 adds  size_weight * |sum_c t_c(t_c-1) - target_total|,
    pinning the TOTAL number of edges fully_connect_communities will create.
    target_total defaults to sum(budget), i.e. generate exactly as many edges
    as the mixing data asks for. Without it the total drifts upward with
    iteration count, so any C calibrated at one swap budget is wrong at
    another; with it, C stops being a sensitive parameter.

    spread_weight > 0 adds  spread_weight * sum_c |t_c - target_size|,
    pulling community sizes toward target_size (default N/C). Use this to
    stop a few very large communities forming. Note it FIGHTS size_weight
    whenever C > ceil(N^2/(sum(B)+N)): perfectly uniform sizes produce
    N(N/C - 1) edges, which is below sum(B) at any larger C, so some spread
    is exactly what generates the missing edges. The two are compatible only
    at C = min_C.

    size_counts is a dict {community_size: how many communities should have
    it}, enforced softly as  count_weight * sum_k |hist[k] - target_k| over
    the sizes you list. Sizes you omit are left completely free, so partial
    knowledge is fine -- give it the two or three sizes you are sure about
    and let the rest settle. Set count_weight = 0 (default) to disable.

    The mean community size is NOT tunable: sum_c t_c = N, so it is N/C for
    every partition.
    """
    cur = np.ascontiguousarray(assignments, dtype=np.int64).copy()
    grp = np.ascontiguousarray(node_groups, dtype=np.int64)
    B = np.zeros((n_groups, n_groups), dtype=np.int64)
    for (g, h), v in budget.items():
        B[g, h] = v
    comp = np.zeros((n_communities, n_groups), dtype=np.int64)
    for k in range(len(cur)):
        comp[cur[k], grp[k]] += 1
    A = (comp.T @ comp).astype(np.int64)
    # community.py builds within-community edges with `src != dst`, so the
    # realised count for a group with itself is sum_c n_g(c)*(n_g(c)-1), not
    # sum_c n_g(c)^2. Subtract N_g from each diagonal entry.
    # Only the initial value needs this: the two conventions differ by the
    # constant N_g, so the per-move delta is identical (2*(n_new-n_old+1))
    # and _loop needs no change.
    A[np.diag_indices(n_groups)] -= comp.sum(axis=0)
    sizes = comp.sum(1).astype(np.int64)
    # callers often thread these through from an outer signature where they
    # default to None; treat None as "off" rather than raising in float()
    size_weight = 0.0 if size_weight is None else float(size_weight)
    spread_weight = 0.0 if spread_weight is None else float(spread_weight)
    count_weight = 0.0 if count_weight is None else float(count_weight)
    if not size_counts:
        count_weight = 0.0
    tt = float(sum(budget.values())) if target_total is None else float(target_total)
    hist_len = int(len(cur)) + 2
    st = np.full(hist_len, -1.0, dtype=np.float64)
    if size_counts:
        for k, v in size_counts.items():
            if 0 <= int(k) < hist_len:
                st[int(k)] = float(v)
    hist = np.bincount(np.bincount(cur, minlength=int(n_communities)), minlength=hist_len).astype(
        np.int64
    )[:hist_len]
    _loop(
        cur,
        grp,
        B,
        comp,
        A,
        sizes,
        int(n_communities),
        int(n_groups),
        int(n_iterations),
        int(kind),
        int(seed),
        size_weight,
        tt,
        spread_weight,
        float(len(cur) / n_communities if target_size is None else target_size),
        count_weight,
        st,
        hist,
    )
    return cur, float(np.abs(A - B).sum())


def error_profile(assign, groups, budget, n_groups, n_communities):
    """Per-pair error split by budget decile -- shows WHERE each loss spends."""
    B = np.zeros((n_groups, n_groups), dtype=np.int64)
    for (g, h), v in budget.items():
        B[g, h] = v
    comp = np.zeros((n_communities, n_groups), dtype=np.int64)
    for i in range(len(assign)):
        comp[assign[i], groups[i]] += 1
    A = comp.T @ comp
    A[np.diag_indices(n_groups)] -= comp.sum(axis=0)
    m = B > 0
    b, a = B[m].astype(float), A[m].astype(float)
    rel = np.abs(a - b) / np.maximum(b, 1)
    q = np.quantile(b, [0.5, 0.9, 0.99])
    out = {}
    for lab, sel in [
        ("light (<p50)", b <= q[0]),
        ("mid (p50-p90)", (b > q[0]) & (b <= q[1])),
        ("heavy (p90-p99)", (b > q[1]) & (b <= q[2])),
        ("top 1%", b > q[2]),
    ]:
        out[lab] = (float(np.abs(a - b)[sel].sum()), float(np.median(rel[sel])))
    return out
