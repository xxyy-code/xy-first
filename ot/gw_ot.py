"""True entropic Gromov-Wasserstein (GW) loss with coupling optimization.

Unlike the old fixed-distance-matrix MSE in ``mmformer_moe2.compute_gw_loss``,
this module optimizes a transport coupling T between two point sets and
minimizes the standard GW objective

    GW(D1, D2) = sum_{i,k} sum_{j,l} |D1_ik - D2_jl|^2 * T_ij * T_kl

with entropic Sinkhorn on the cross-feature cost for a fast initial coupling,
then a few conditional-gradient / mirror-descent refinements on the GW energy.

All ops are differentiable: gradients flow to both point sets (and thus the
segmentation features), not just to the coupling.
"""
import torch


def _normalize_weights(x, eps=1e-9):
    x = x.clamp_min(eps)
    return x / x.sum().clamp_min(eps)


def sinkhorn(log_T, mu, nu, iters=30, tau=1.0):
    """Sinkhorn normalize a log-coupling to match marginals mu, nu.

    Args:
        log_T: [N, M] log of unnormalized coupling (e.g. -C/eps)
        mu: [N] source mass (sums to 1)
        nu: [M] target mass (sums to 1)
        iters: Sinkhorn iterations
        tau: temperature for log-scaling
    Returns:
        T: [N, M] coupling with row/col marginals mu/nu
    """
    log_mu = torch.log(mu.clamp_min(1e-12))
    log_nu = torch.log(nu.clamp_min(1e-12))
    u = torch.zeros_like(mu)
    v = torch.zeros_like(nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(log_T + v.unsqueeze(0), dim=1)
        v = log_nu - torch.logsumexp(log_T + u.unsqueeze(1), dim=0)
    return torch.exp(log_T + u.unsqueeze(1) + v.unsqueeze(0))


def gw_tensor_product(D1, D2, T):
    """Compute sum_{i,k,j,l} |D1_ik - D2_jl|^2 * T_ij * T_kl.

    Memory-efficient O(N^2 M + N M^2) form (never materializes 4-D tensor).

    Uses:
        sum_{ijkl} (D1_ik - D2_jl)^2 T_ij T_kl
          = sum_{ik} D1_ik^2 * a_i * a_k           (a = T.sum(1) = mu)
          + sum_{jl} D2_jl^2 * b_j * b_l           (b = T.sum(0) = nu)
          - 2 * sum_{ijkl} D1_ik D2_jl T_ij T_kl

    The cross term: D1 (NxN), T (NxM), D2 (MxM)
        cross = trace(D1 @ T @ D2 @ T^T)
    """
    a = T.sum(dim=1)  # [N]
    b = T.sum(dim=0)  # [M]

    term1 = (D1.pow(2)).mul(torch.outer(a, a)).sum()
    term2 = (D2.pow(2)).mul(torch.outer(b, b)).sum()

    # cross = sum_{ik} D1_ik * (T @ D2 @ T^T)_ik
    A = T @ D2 @ T.t()          # [N, N]
    cross = (D1 * A).sum()

    return term1 + term2 - 2.0 * cross


def gw_gradient_wrt_T(D1, D2, T):
    """d GW / d T  (up to standard factor, without 4-D unfold).

    From the decomposition:
        term1 depends only on a = T.sum(1)
        term2 depends only on b = T.sum(0)
        cross = trace(D1 @ T @ D2 @ T^T)

    d term1 / dT_ij = 2 * sum_k D1_ik^2 * a_k     -> broadcast over j
    d term2 / dT_ij = 2 * sum_l D2_jl^2 * b_l     -> broadcast over i
    d cross / dT    = D1 @ T @ D2 + D1 @ T @ D2^T
                      (symmetric D2 -> 2 * D1 @ T @ D2)
    """
    a = T.sum(dim=1)  # [N]
    b = T.sum(dim=0)  # [M]

    D1_sq_row = (D1.pow(2) @ a).unsqueeze(1)      # [N,1]
    D2_sq_col = (D2.pow(2) @ b).unsqueeze(0)      # [1,M]

    g = 2.0 * D1_sq_row + 2.0 * D2_sq_col
    g = g - 2.0 * (D1 @ T @ D2)
    g = g - 2.0 * (D1 @ T @ D2.t())
    return g


def entropic_gw_loss(
    D1, D2, feats1=None, feats2=None,
    mu=None, nu=None,
    eps=0.05,
    sinkhorn_iters=30,
    cg_iters=5,
    cg_sinkhorn_iters=20,
    return_coupling=False,
):
    """Entropic GW loss between two intra-distance matrices.

    Args:
        D1: [N, N] pairwise distances for source (e.g. fuse keypoints)
        D2: [M, M] pairwise distances for target (e.g. bi keypoints)
        feats1/feats2: [N, C], [M, C] optional features for an initial
            cross-cost Sinkhorn coupling (good initialization). If None,
            a uniform coupling is used.
        mu/nu: [N], [M] masses; default uniform
        eps: entropic regularization
        sinkhorn_iters: iterations for the initial coupling
        cg_iters: conditional-gradient refinements on the true GW objective
        cg_sinkhorn_iters: inner Sinkhorn for each CG linearization solve
        return_coupling: also return the optimized T
    Returns:
        gw: scalar GW loss
        (optional) T: [N, M] optimized coupling
    """
    device = D1.device
    dtype = D1.dtype
    N, M = D1.shape[0], D2.shape[0]

    if mu is None:
        mu = torch.full((N,), 1.0 / N, device=device, dtype=dtype)
    else:
        mu = _normalize_weights(mu.to(device=device, dtype=dtype))
    if nu is None:
        nu = torch.full((M,), 1.0 / M, device=device, dtype=dtype)
    else:
        nu = _normalize_weights(nu.to(device=device, dtype=dtype))

    # ---- initial coupling: Sinkhorn on cross-feature cost ----
    if feats1 is not None and feats2 is not None and N > 0 and M > 0:
        C = torch.cdist(feats1, feats2)  # [N, M]
        C = C / (C.mean().clamp_min(1e-8))
        log_T0 = -C / max(eps, 1e-6)
    else:
        log_T0 = torch.zeros(N, M, device=device, dtype=dtype)

    T = sinkhorn(log_T0, mu, nu, iters=sinkhorn_iters, tau=1.0)

    # ---- conditional gradient / mirror descent on the true GW objective ----
    for _ in range(max(cg_iters, 0)):
        G = gw_gradient_wrt_T(D1, D2, T)
        G = G / (G.abs().mean().clamp_min(1e-8))
        # Linearized entropic OT subproblem: min <G, S> - eps*H(S)
        S = sinkhorn(-G / max(eps, 1e-6), mu, nu, iters=cg_sinkhorn_iters)
        # simple fixed step; 0<gamma<=1 keeps S on the simplex
        gamma = 0.5
        T = (1.0 - gamma) * T + gamma * S
        T = T / T.sum().clamp_min(1e-8)

    gw = gw_tensor_product(D1, D2, T)

    if return_coupling:
        return gw, T
    return gw


def pairwise_dist(x, squared=False):
    """Pairwise Euclidean distances [N, N]."""
    d = torch.cdist(x, x)
    if squared:
        return d.pow(2)
    return d
