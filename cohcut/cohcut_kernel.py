"""
cohcut_kernel.py -- the gradient-mode kernel and the compression operators.

Builds on cohalign_core (model, channels) and cohalign_rates (restricted
generator, response terms).  Everything here is computed from a classical
description of the circuit, the noise model, the prepared input(s), the
readout and the initialisation prior.

Objects
-------
1.  all_gradients(model, psi0, theta, beta, channel, gamma)
        The exact derivative of the readout expectation with respect to
        EVERY trainable phase, from one forward pass and one backward pass
        (adjoint method).  Works noiselessly and under noise, because the
        Heisenberg readout is propagated backwards through the adjoint
        channel.  Validated against the parameter-shift rule in Phase A.

2.  gradient_kernel(model, psi0_list, beta, theta_draws, channel, gamma)
        The prior-averaged gradient Gram matrix
            K_ij(gamma) = E_theta E_x [ g_i(gamma, theta, x) g_j(gamma, theta, x) ],
        the parameter-space dual of the tangent kernel at initialisation.
        Its diagonal is the gradient second moment M2_i of CohAlign.

3.  response_matrix(model, psi0_list, beta, theta_draws, channel)
        The first-order response matrix Lambda with
            K(gamma) = K(0) - 2 gamma Lambda + O(gamma^2),
            Lambda_ij = -1/2 sum_ell E[ g_i^0 h_{j,ell} + g_j^0 h_{i,ell} ],
        assembled from the same per-slot response terms h_{i,ell} that
        CohAlign validates for the diagonal.  The forward states, the
        Heisenberg readouts and the pre-insertion generator images
        L(rho_ell) are shared across all parameters of one draw.

4.  Compression operators on a kernel K (P x P) with an orthonormal
    direction matrix U (P x P'):
        prune_cost(K')          = diagonal of K' = U^T K U
        merge_cost(K', a, b)    = (K'_aa + K'_bb)/2 - |K'_ab|
        greedy_compress(K, ...) repeatedly performs the cheapest admissible
                                operation; returns the direction matrix,
                                the action log and the cumulative cost.
    Both operations are projections of K onto a subspace of parameter
    space and the cost of each is the trace it discards.

5.  effective_dimension(K): participation ratio (tr K)^2 / tr(K^2) and the
    exponential of the spectral entropy of K / tr K.

6.  edge_eviction_map(...): distortion ||K_{-e} - K||_F / ||K||_F and the
    trace change for the removal of each hopping gate.
"""
import time
import numpy as np
from cohalign_core import (embed_one_qubit, PAULI_Z, I2, NoiseChannel,
                           InhomogeneousDephasing, SiteDependentAmpDamp,
                           CorrelatedDephasing, CoherentDissipativeMix,
                           SiteZOverRotation, _apply_1q_kraus)

# ------------------------------------------------------------- utilities
def param_list(model):
    """Ordered parameter index list [(ell, q)] with i = ell * n + q."""
    return [(ell, q) for ell in range(model.L) for q in range(model.n)]

def param_index(model, ell, q):
    return ell * model.n + q

def z_signs(n):
    """z[q, s] = +1 if bit q of basis state s is 0 else -1  (Z_q diagonal)."""
    s = np.arange(2 ** n)
    return np.array([1.0 - 2.0 * ((s >> q) & 1) for q in range(n)])


# ------------------------------------------------------- gauge structure
def gauge_null_basis(model):
    """Directions in phase space along which the noiseless circuit function
    is exactly invariant (Proposition: gauge redundancy of the brickwork
    ansatz).  A common phase on the two ends of a hopping gate commutes
    with that gate and is absorbed by the next Rz layer; in the last layer
    it commutes with the diagonal readout.  An uncoupled site (chain) is
    absorbed forward likewise.  Returns G with orthonormalised columns
    (P x dim G) and the raw generating vectors."""
    n, L = model.n, model.L
    P = L * n
    vecs = []
    for ell in range(L):
        coupled = set()
        for j in model.E[ell]:
            q1, q2 = j, (j + 1) % n
            coupled |= {q1, q2}
            v = np.zeros(P)
            v[ell * n + q1] += 1.0; v[ell * n + q2] += 1.0
            if ell < L - 1:
                v[(ell + 1) * n + q1] -= 1.0; v[(ell + 1) * n + q2] -= 1.0
            vecs.append(v)
        for q in range(n):
            if q in coupled:
                continue
            v = np.zeros(P)
            v[ell * n + q] += 1.0
            if ell < L - 1:
                v[(ell + 1) * n + q] -= 1.0
            vecs.append(v)
    Graw = np.array(vecs).T if vecs else np.zeros((P, 0))
    Q, _ = np.linalg.qr(Graw)
    return Q, Graw

def relative_phase_basis(model):
    """The lossless reduced coordinates: one relative phase per hopping
    gate, direction (e_{ell,q} - e_{ell,q+1})/sqrt(2).  Returns A (P x
    n_gates) and the gate labels [(ell, j)].  theta = A phi realises every
    function of the full ansatz (gauge fixing)."""
    n, L = model.n, model.L
    P = L * n
    cols, labels = [], []
    for ell in range(L):
        for j in model.E[ell]:
            q1, q2 = j, (j + 1) % n
            v = np.zeros(P)
            v[ell * n + q1] = 1.0 / np.sqrt(2.0)
            v[ell * n + q2] = -1.0 / np.sqrt(2.0)
            cols.append(v); labels.append((ell, j))
    return np.array(cols).T, labels

def gauge_fix(model, theta):
    """Project theta onto the relative-phase gauge (antisymmetric on every
    hopping edge of its own layer) by pushing common phases forward layer
    by layer; the returned theta_gf gives the same noiseless function."""
    n, L = model.n, model.L
    t = theta.copy()
    for ell in range(L):
        coupled = set()
        for j in model.E[ell]:
            q1, q2 = j, (j + 1) % n
            coupled |= {q1, q2}
            s = 0.5 * (t[ell, q1] + t[ell, q2])
            t[ell, q1] -= s; t[ell, q2] -= s
            if ell < L - 1:
                t[ell + 1, q1] += s; t[ell + 1, q2] += s
        for q in range(n):
            if q not in coupled:
                s = t[ell, q]
                t[ell, q] = 0.0
                if ell < L - 1:
                    t[ell + 1, q] += s
    return t

def gauge_leakage(K, G):
    """Fraction of the kernel supported on the gauge directions,
    ||G^T K G||_F / ||K||_F  (zero for every local-Z-covariant channel)."""
    nK = float(np.linalg.norm(K))
    return float(np.linalg.norm(G.T @ K @ G) / nK) if nK > 0 else np.nan

# ------------------------------------------------------ adjoint channels
def has_adjoint(channel):
    """True if the Heisenberg dual of the channel is available: a user
    adjoint_apply(M, gamma, n) method, a kraus_single(gamma) implementation
    or one of the structured suite classes.  Without it the noisy gradient
    falls back to the parameter-shift rule (slower, still exact)."""
    if hasattr(channel, "adjoint_apply"):
        return True
    if isinstance(channel, (CorrelatedDephasing, InhomogeneousDephasing,
                            SiteDependentAmpDamp, CoherentDissipativeMix,
                            SiteZOverRotation)):
        return True
    try:
        channel.kraus_single(0.01)
        return True
    except NotImplementedError:
        return False

def channel_adjoint_apply(channel, M, gamma, n):
    """Heisenberg dual Phi^dagger of every channel in the CohAlign suite,
    so that Tr(A Phi(B)) = Tr(Phi^dagger(A) B).  Kraus channels: sum_K
    K^dag M K.  Structured channels are handled by class; a user channel
    may supply adjoint_apply(M, gamma, n) directly."""
    if hasattr(channel, "adjoint_apply"):
        return channel.adjoint_apply(M, gamma, n)
    if isinstance(channel, CorrelatedDephasing):
        return channel.apply(M, gamma, n)          # Z Z Hermitian: self-dual
    if isinstance(channel, InhomogeneousDephasing):
        return channel.apply(M, gamma, n)          # Z Hermitian: self-dual
    if isinstance(channel, SiteDependentAmpDamp):
        for q in range(n):
            gq = float(gamma * channel.weights[q])
            if gq <= 0:
                continue
            Ks = [np.array([[1, 0], [0, np.sqrt(1 - gq)]], dtype=complex),
                  np.array([[0, np.sqrt(gq)], [0, 0]], dtype=complex)]
            M = _apply_1q_kraus(M, [K.conj().T for K in Ks], q, n)
        return M
    if isinstance(channel, CoherentDissipativeMix):
        # apply = damping o rotation  ->  dual = rotation^dag o damping^dag
        Ks = [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
              np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
        for q in range(n):
            M = _apply_1q_kraus(M, [K.conj().T for K in Ks], q, n)
        eps = channel.epsilon_ratio * gamma
        Urot = np.array([[np.exp(-1j * eps / 2), 0],
                         [0, np.exp(+1j * eps / 2)]], dtype=complex)
        for q in range(n):
            M = _apply_1q_kraus(M, [Urot.conj().T], q, n)
        return M
    if isinstance(channel, SiteZOverRotation):
        for q in range(n):
            c = q / (n - 1) if n > 1 else 0.0
            eps = gamma * c
            Urot = np.array([[np.exp(-1j * eps / 2), 0],
                             [0, np.exp(+1j * eps / 2)]], dtype=complex)
            M = _apply_1q_kraus(M, [Urot.conj().T], q, n)
        return M
    # generic single-qubit Kraus channel (amp_damp, dephase, depol, x_err,
    # biased_pauli and any user channel exposing kraus_single)
    Ks = [K.conj().T for K in channel.kraus_single(gamma)]
    for q in range(n):
        M = _apply_1q_kraus(M, Ks, q, n)
    return M

def check_adjoint(channel, n, gamma=0.05, seed=0, trials=3):
    """max |Tr(A Phi(B)) - Tr(Phi^dag(A) B)| over random A, B."""
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    worst = 0.0
    for _ in range(trials):
        A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        B = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        lhs = np.trace(A @ channel.apply(B, gamma, n))
        rhs = np.trace(channel_adjoint_apply(channel, A, gamma, n) @ B)
        worst = max(worst, abs(lhs - rhs) / max(abs(lhs), 1e-30))
    return float(worst)


# ------------------------------------------------- fast layer primitives
_UX_CACHE = {}
_MASK_CACHE = {}

def xy_layers(model, beta):
    """Cached XY-layer unitaries for a frozen hopping background."""
    key = (model.n, model.L, model.topology, beta.tobytes())
    if key not in _UX_CACHE:
        _UX_CACHE[key] = [model.xy_layer(beta[ell], ell)
                          for ell in range(model.L)]
        if len(_UX_CACHE) > 64:
            _UX_CACHE.pop(next(iter(_UX_CACHE)))
    return _UX_CACHE[key]

def z_diag(model, theta_ell):
    """Diagonal of the Rz layer, vectorised: exp(-i/2 sum_q theta_q z_q(s))."""
    zs = z_signs(model.n)                       # (n, dim)
    return np.exp(-0.5j * (np.asarray(theta_ell) @ zs))

def conj_diag(d, M):
    """U M U^dag for diagonal U = diag(d)."""
    return (d[:, None] * M) * d.conj()[None, :]

def _dephasing_mask(channel, gamma, n):
    """Elementwise action mask W (dim x dim) of the dephasing-type channels,
    exact: M -> M * W.  dephase / inhom_dephase: product over qubits of
    (1 - 2 gamma_q) on elements whose bit q differs; corr_dephase: product
    over edges of (1 - 2 gamma) on elements whose edge parity differs."""
    from cohalign_core import Dephasing, InhomogeneousDephasing, CorrelatedDephasing
    dim = 2 ** n
    s = np.arange(dim)
    bits = np.array([(s >> q) & 1 for q in range(n)])       # (n, dim)
    W = np.ones((dim, dim))
    if isinstance(channel, Dephasing):
        for q in range(n):
            diff = bits[q][:, None] != bits[q][None, :]
            W = W * np.where(diff, 1.0 - 2.0 * gamma, 1.0)
    elif isinstance(channel, InhomogeneousDephasing):
        for q in range(n):
            gq = gamma * channel.weights[q]
            diff = bits[q][:, None] != bits[q][None, :]
            W = W * np.where(diff, 1.0 - 2.0 * gq, 1.0)
    elif isinstance(channel, CorrelatedDephasing):
        for (i, j) in channel.edges:
            par = bits[i] ^ bits[j]
            diff = par[:, None] != par[None, :]
            W = W * np.where(diff, 1.0 - 2.0 * gamma, 1.0)
    else:
        return None
    return W

def fast_apply(channel, M, gamma, n):
    """channel.apply with an exact elementwise fast path for the
    dephasing family (self-adjoint, so it also serves the dual)."""
    key = (type(channel).__name__, getattr(channel, "name", ""),
           tuple(np.round(getattr(channel, "weights", np.zeros(0)), 12)),
           tuple(getattr(channel, "edges", ())), float(gamma), n)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = _dephasing_mask(channel, gamma, n)
        if len(_MASK_CACHE) > 256:
            _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
    W = _MASK_CACHE[key]
    if W is None:
        return channel.apply(M, gamma, n)
    return M * W

def fast_adjoint_apply(channel, M, gamma, n):
    W = _MASK_CACHE.get((type(channel).__name__, getattr(channel, "name", ""),
                         tuple(np.round(getattr(channel, "weights", np.zeros(0)), 12)),
                         tuple(getattr(channel, "edges", ())), float(gamma), n))
    if W is None:
        W = _dephasing_mask(channel, gamma, n)
    if W is None:
        return channel_adjoint_apply(channel, M, gamma, n)
    return M * W

# ---------------------------------------------------- forward / gradients
def evolve_from(model, psi0, theta, beta, channel=None, gamma=0.0):
    """Density matrix after L layers from an arbitrary pure input psi0."""
    rho = np.outer(psi0, psi0.conj())
    Ux_l = xy_layers(model, beta)
    for ell in range(model.L):
        rho = conj_diag(z_diag(model, theta[ell]), rho)
        rho = Ux_l[ell] @ rho @ Ux_l[ell].conj().T
        if channel is not None and gamma > 0:
            rho = fast_apply(channel, rho, gamma, model.n)
    return rho

def output_from(model, psi0, theta, beta, channel=None, gamma=0.0):
    rho = evolve_from(model, psi0, theta, beta, channel, gamma)
    return float(np.real(np.trace(model.readout @ rho)))

def all_gradients(model, psi0, theta, beta, channel=None, gamma=0.0,
                  return_value=False):
    """Exact derivative of f = Tr(O_B rho_L) w.r.t. every phase theta[ell, q]
    (adjoint method).  Returns g with shape (L, n); optionally also f.

    Forward: rho_z[ell] = U_z rho U_z^dag is the state right after the Rz
    layer of layer ell.  Backward: O_ins[ell] is the Heisenberg readout at
    that point, propagated through the adjoint channel and the XY block.
    g[ell, q] = Re Tr( O_ins[ell] (-i/2) [Z_q, rho_z[ell]] ).
    """
    n, L = model.n, model.L
    noisy = channel is not None and gamma > 0
    if noisy and not has_adjoint(channel):
        g = parameter_shift_all(model, psi0, theta, beta, channel, gamma)
        if return_value:
            return g, output_from(model, psi0, theta, beta, channel, gamma)
        return g
    rho = np.outer(psi0, psi0.conj())
    Ux_l = xy_layers(model, beta)
    dz = [z_diag(model, theta[ell]) for ell in range(L)]
    rho_z = []
    for ell in range(L):
        rz = conj_diag(dz[ell], rho)
        rho_z.append(rz)
        rho = Ux_l[ell] @ rz @ Ux_l[ell].conj().T
        if noisy:
            rho = fast_apply(channel, rho, gamma, n)
    f = float(np.real(np.trace(model.readout @ rho)))
    zs = z_signs(n)
    g = np.zeros((L, n))
    O = model.readout
    for ell in range(L - 1, -1, -1):
        if noisy:
            O = fast_adjoint_apply(channel, O, gamma, n)
        Ux = Ux_l[ell]
        O_ins = Ux.conj().T @ O @ Ux
        M = rho_z[ell] @ O_ins - O_ins @ rho_z[ell]
        d = np.diag(M)
        g[ell] = np.real(-0.5j * (zs @ d))
        O = conj_diag(dz[ell].conj(), O_ins)
    return (g, f) if return_value else g

def parameter_shift_all(model, psi0, theta, beta, channel=None, gamma=0.0,
                        shift=np.pi / 2):
    """Reference: parameter-shift gradient of every phase (2 L n circuits)."""
    g = np.zeros((model.L, model.n))
    for ell in range(model.L):
        for q in range(model.n):
            tp, tm = theta.copy(), theta.copy()
            tp[ell, q] += shift
            tm[ell, q] -= shift
            g[ell, q] = 0.5 * (output_from(model, psi0, tp, beta, channel, gamma)
                               - output_from(model, psi0, tm, beta, channel, gamma))
    return g

# ------------------------------------------------------- the kernel K(gamma)
def draw_thetas(n_draws, L, n, delta_init=0.05, seed=1):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-delta_init, delta_init, size=(L, n))
            for _ in range(n_draws)]

def gradient_kernel(model, psi0_list, beta, theta_draws, channel=None,
                    gamma=0.0):
    """K_ij(gamma) = E_theta E_x[g_i g_j].  Returns (K, G) with G the
    (n_draws * n_inputs) x P matrix of gradient vectors (rows), so that
    K = G^T G / N and bootstraps can resample rows."""
    rows = []
    for theta in theta_draws:
        for psi0 in psi0_list:
            rows.append(all_gradients(model, psi0, theta, beta, channel,
                                      gamma).ravel())
    G = np.asarray(rows)
    K = G.T @ G / len(G)
    return K, G

# ----------------------------------------------- first-order response matrix
def all_response_terms(model, psi0, theta, beta, channel, gamma_probe=1e-3,
                       adjoint_form=True):
    """Noiseless derivative g0_i and per-slot first-order response terms
    h_{i,ell} for EVERY parameter i = (ell_i, q_i) and every noise slot ell,
    sharing the forward states, the Heisenberg readouts and the generator
    images L(rho_ell) across parameters.  Per parameter this reproduces
    cohalign_rates.response_terms exactly (Phase A checks it)."""
    n, L = model.n, model.L
    P = L * n
    adjoint_form = adjoint_form and has_adjoint(channel)
    Lch = lambda X: (fast_apply(channel, X, gamma_probe, n) - X) / gamma_probe
    # forward: rho_z[ell] (after Rz), rho_slot[ell] (after XY, at the noise slot)
    rho = np.outer(psi0, psi0.conj())
    rho_z, rho_slot = [], []
    Ux_l = xy_layers(model, beta)
    Uz_l = [np.diag(z_diag(model, theta[ell])) for ell in range(L)]
    for ell in range(L):
        Uz = Uz_l[ell]; Ux = Ux_l[ell]
        rz = Uz @ rho @ Uz.conj().T
        rho = Ux @ rz @ Ux.conj().T
        rho_z.append(rz); rho_slot.append(rho)
    # Heisenberg readout at every slot (noiseless)
    OB_slot = [None] * L
    OB_slot[L - 1] = model.readout
    for ell in range(L - 2, -1, -1):
        Ul = Ux_l[ell + 1] @ Uz_l[ell + 1]
        OB_slot[ell] = Ul.conj().T @ OB_slot[ell + 1] @ Ul
    # generator image of the states at every slot (shared by all parameters)
    Lrho_slot = [Lch(rho_slot[ell]) for ell in range(L)]
    # adjoint generator image of the readouts (shared by all parameters):
    # Tr(O L(D)) = Tr(L^dag(O) D), so the channel is applied once per slot
    if adjoint_form:
        Ldag = lambda X: (fast_adjoint_apply(channel, X, gamma_probe, n) - X) / gamma_probe
        LdOB_slot = [Ldag(OB_slot[ell]) for ell in range(L)]
    zs = z_signs(n)
    g0 = np.zeros(P)
    h = np.zeros((P, L))
    for ell_i in range(L):
        Ux_i = Ux_l[ell_i]
        OB_ins = Ux_i.conj().T @ OB_slot[ell_i] @ Ux_i
        for q_i in range(n):
            i = ell_i * n + q_i
            Zq = np.diag(zs[q_i]).astype(complex)
            rz = rho_z[ell_i]
            C = -0.5j * (Zq @ rz - rz @ Zq)
            D = Ux_i @ C @ Ux_i.conj().T
            g0[i] = float(np.real(np.trace(OB_slot[ell_i] @ D)))
            # post-insertion slots: forward propagate the derivative operator
            if adjoint_form:
                h[i, ell_i] = float(np.real(np.trace(LdOB_slot[ell_i] @ D)))
            else:
                h[i, ell_i] = float(np.real(np.trace(OB_slot[ell_i] @ Lch(D))))
            for ell in range(ell_i + 1, L):
                Ul = Ux_l[ell] @ Uz_l[ell]
                D = Ul @ D @ Ul.conj().T
                if adjoint_form:
                    h[i, ell] = float(np.real(np.trace(LdOB_slot[ell] @ D)))
                else:
                    h[i, ell] = float(np.real(np.trace(OB_slot[ell] @ Lch(D))))
            # pre-insertion slots: backward propagate the response functional
            if ell_i >= 1:
                F = -0.5j * (OB_ins @ Zq - Zq @ OB_ins)
                F = Uz_l[ell_i].conj().T @ F @ Uz_l[ell_i]
                h[i, ell_i - 1] = float(np.real(np.trace(F @ Lrho_slot[ell_i - 1])))
                for ell in range(ell_i - 2, -1, -1):
                    Ul = Ux_l[ell + 1] @ Uz_l[ell + 1]
                    F = Ul.conj().T @ F @ Ul
                    h[i, ell] = float(np.real(np.trace(F @ Lrho_slot[ell])))
    return g0, h

def response_matrix(model, psi0_list, beta, theta_draws, channel,
                    gamma_probe=1e-3, return_draws=False, adjoint_form=True):
    """First-order response matrix Lambda (P x P), the per-slot matrices
    Lambda^(ell), and the noiseless kernel K0 on the same draws.
        K(gamma) = K0 - 2 gamma Lambda + O(gamma^2).
    Lambda^(ell)_ij = -1/2 E[g_i h_{j,ell} + g_j h_{i,ell}]."""
    P = model.L * model.n
    L = model.L
    Lam_slot = np.zeros((L, P, P))
    K0 = np.zeros((P, P))
    N = 0
    per_draw = []
    for theta in theta_draws:
        for psi0 in psi0_list:
            g0, h = all_response_terms(model, psi0, theta, beta, channel,
                                       gamma_probe, adjoint_form)
            K0 += np.outer(g0, g0)
            for ell in range(L):
                X = np.outer(g0, h[:, ell])
                Lam_slot[ell] += -0.5 * (X + X.T)
            N += 1
            if return_draws:
                per_draw.append((g0, h))
    K0 /= N
    Lam_slot /= N
    out = {"Lambda": Lam_slot.sum(axis=0), "Lambda_slot": Lam_slot,
           "K0": K0, "n_samples": N}
    if return_draws:
        out["draws"] = per_draw
    return out

def first_order_kernel(K0, Lam, gamma):
    return K0 - 2.0 * gamma * Lam

# -------------------------------------------------- spectral summaries
def effective_dimension(K, tol=1e-10):
    """Participation ratio and exponential spectral entropy of K."""
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    w = np.clip(w, 0.0, None)
    tr = float(w.sum())
    if tr <= tol:
        return {"trace": tr, "d_pr": 0.0, "d_ent": 0.0, "rank": 0,
                "eigs": w}
    pr = tr ** 2 / float(np.sum(w ** 2))
    p = w / tr
    p = p[p > 0]
    ent = float(np.exp(-np.sum(p * np.log(p))))
    rank = int(np.sum(w > tol * w.max()))
    return {"trace": tr, "d_pr": float(pr), "d_ent": ent, "rank": rank,
            "eigs": w}

def normalised_kernel(K, floor=1e-30):
    d = np.sqrt(np.clip(np.diag(K), floor, None))
    return K / np.outer(d, d)

# ------------------------------------------------- compression operators
def merge_cost_matrix(Kc, rule="equal"):
    """Cost of merging every pair of current directions.
    equal   : (K_aa + K_bb)/2 - |K_ab|   (tie with coefficients +-1/sqrt2)
    weighted: lambda_min of the 2x2 block  (optimal rank-one retention)"""
    d = np.diag(Kc)
    if rule == "equal":
        C = 0.5 * (d[:, None] + d[None, :]) - np.abs(Kc)
    elif rule == "weighted":
        half = 0.5 * (d[:, None] - d[None, :])
        C = 0.5 * (d[:, None] + d[None, :]) - np.sqrt(half ** 2 + Kc ** 2)
    else:
        raise ValueError(rule)
    np.fill_diagonal(C, np.inf)
    return C

def greedy_compress(K, n_keep, allow_merge=True, allow_prune=True,
                    merge_rule="equal", rel_floor=1e-12):
    """Greedy HOPE-style encoding loop on the kernel K.

    State: orthonormal direction matrix U (P x P'), current kernel
    Kc = U^T K U.  Each step performs the cheapest admissible action:
      prune a       : drop column a, cost Kc_aa
      merge (a, b)  : equal rule    -> (u_a + s u_b)/sqrt2, s = sign(Kc_ab),
                                       cost (Kc_aa + Kc_bb)/2 - |Kc_ab|
                      weighted rule -> top eigenvector of the 2x2 block,
                                       cost lambda_min of that block
    until P' == n_keep.  A merge must be strictly cheaper than the cheapest
    prune (a tie between two dead knobs is resolved by pruning).  Returns
    U, Kc, the action log, the merge groups with their coefficients, and the
    trace bookkeeping.
    """
    P = K.shape[0]
    U = np.eye(P)
    Kc = K.copy()
    tr0 = float(np.trace(K))
    scale = float(np.abs(K).max()) if np.abs(K).max() > 0 else 1.0
    actions = []
    cum = 0.0
    step = 0
    while U.shape[1] > n_keep:
        best = None
        if allow_prune:
            d = np.diag(Kc)
            a = int(np.argmin(d))
            best = ("prune", a, -1, float(d[a]), None)
        if allow_merge and U.shape[1] >= 2:
            C = merge_cost_matrix(Kc, merge_rule)
            ab = np.unravel_index(int(np.argmin(C)), C.shape)
            c = float(C[ab])
            if best is None or c < best[3] - 1e-12 * scale:
                a, b = int(ab[0]), int(ab[1])
                if merge_rule == "equal":
                    sgn = 1.0 if Kc[a, b] >= 0 else -1.0
                    coef = (1.0 / np.sqrt(2.0), sgn / np.sqrt(2.0))
                else:
                    blk = np.array([[Kc[a, a], Kc[a, b]], [Kc[a, b], Kc[b, b]]])
                    w, V = np.linalg.eigh(blk)
                    v = V[:, 1]
                    if v[0] < 0:
                        v = -v
                    coef = (float(v[0]), float(v[1]))
                best = ("merge", a, b, c, coef)
        kind, a, b, cost, coef = best
        if kind == "prune":
            keep = [j for j in range(U.shape[1]) if j != a]
            U = U[:, keep]
        else:
            u_new = coef[0] * U[:, a] + coef[1] * U[:, b]
            keep = [j for j in range(U.shape[1]) if j not in (a, b)]
            U = np.column_stack([U[:, keep], u_new])
        Kc = U.T @ K @ U
        cum += max(cost, 0.0)
        step += 1
        actions.append({"step": step, "kind": kind, "a": a, "b": b,
                        "coef_a": None if coef is None else coef[0],
                        "coef_b": None if coef is None else coef[1],
                        "cost": cost, "cum_cost": cum,
                        "trace_kept": float(np.trace(Kc)),
                        "frac_kept": float(np.trace(Kc) / tr0) if tr0 > 0 else np.nan,
                        "n_dirs": U.shape[1]})
    groups = []
    for j in range(U.shape[1]):
        members = [(int(i), float(U[i, j])) for i in range(P)
                   if abs(U[i, j]) > rel_floor]
        groups.append(members)
    return {"U": U, "Kc": Kc, "actions": actions, "groups": groups,
            "trace0": tr0, "trace_kept": float(np.trace(Kc)),
            "merge_rule": merge_rule}

def groups_to_string(groups, label_fn=lambda i: str(i)):
    """Human-readable merge groups: 'L0:(0,1) | 0.71*L1:(1,2) -0.71*L3:(7,0)'."""
    parts = []
    for g in groups:
        if len(g) == 1:
            parts.append(label_fn(g[0][0]))
        else:
            parts.append(" ".join(f"{w:+.2f}*{label_fn(i)}" for i, w in g))
    return " | ".join(parts)

def projector_distance(U, V):
    """d_Pi(U, V) = ||U U^T - V V^T||_F / sqrt(2k): zero iff the retained
    subspaces coincide, invariant to basis changes within a subspace."""
    k = U.shape[1]
    return float(np.linalg.norm(U @ U.T - V @ V.T) / np.sqrt(2 * k))

def subspace_regret(U_ref, U_alt, K):
    """Trace retained by U_alt minus trace retained by U_ref, both measured
    on the kernel K, as a fraction of tr K (positive: U_alt retains more)."""
    tr = float(np.trace(K))
    return float((np.trace(U_alt.T @ K @ U_alt) - np.trace(U_ref.T @ K @ U_ref)) / tr) if tr > 0 else np.nan

def action_margin_certificate(K0, Kx, n_keep, merge_rule="equal"):
    """Replay the greedy sequence on K0 and, at every step, compare the
    margin m between the cheapest and second-cheapest admissible action
    with 2 ||U^T (Kx - K0) U||_op.  While m exceeds that bound the step is
    certified not to change under the perturbation Kx - K0 (unit-norm
    discarded directions).  Returns the per-step record and the index of
    the first uncertified step (None if every step is certified)."""
    P = K0.shape[0]
    # dead knobs (zero noiseless capacity) are removed first at zero cost and
    # tie with one another; they are outside the light cone and dead under
    # every channel, so the certificate starts after them
    d0 = np.diag(K0); live = d0 > 1e-10 * d0.max()
    U = np.eye(P)[:, live]
    rec = []
    first_fail = None
    step = 0
    while U.shape[1] > n_keep:
        Kc = U.T @ K0 @ U
        cands = [("prune", a, -1, float(Kc[a, a])) for a in range(U.shape[1])]
        if U.shape[1] >= 2:
            C = merge_cost_matrix(Kc, merge_rule)
            iu = np.triu_indices(U.shape[1], 1)
            cands += [("merge", int(a), int(b), float(C[a, b])) for a, b in zip(*iu)]
        cands.sort(key=lambda c: c[3])
        best, second = cands[0], cands[1]
        dK = U.T @ (Kx - K0) @ U
        bound = 2.0 * float(np.linalg.norm(dK, 2))
        margin = second[3] - best[3]
        step += 1
        certified = margin > bound
        rec.append({"step": step, "kind": best[0], "a": best[1], "b": best[2],
                    "margin": margin, "bound": bound, "certified": certified})
        if not certified and first_fail is None:
            first_fail = step
        # apply the best action exactly as greedy_compress would
        res = greedy_compress(U.T @ K0 @ U, U.shape[1] - 1, merge_rule=merge_rule)
        U = U @ res["U"]
    # exact sequential comparison: first step at which the greedy sequence on
    # Kx departs from the sequence on K0 (dead knobs removed identically)
    K0l = K0[np.ix_(live, live)]; Kxl = Kx[np.ix_(live, live)]
    s0 = greedy_compress(K0l, n_keep, merge_rule=merge_rule)["actions"]
    sx = greedy_compress(Kxl, n_keep, merge_rule=merge_rule)["actions"]
    first_div = None
    for k, (p, q) in enumerate(zip(s0, sx), start=1):
        if (p["kind"], p["a"], p["b"]) != (q["kind"], q["a"], q["b"]):
            first_div = k; break
    return {"steps": rec, "first_uncertified": first_fail,
            "n_certified": sum(r["certified"] for r in rec),
            "n_dead_removed": int((~live).sum()),
            "first_divergent_step": first_div}

def psd_status(K, tol=1e-10):
    """(is_psd, min_eig / max_abs_entry)."""
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    m = float(np.abs(K).max()) if np.abs(K).max() > 0 else 1.0
    return bool(w.min() >= -tol * m), float(w.min() / m)

def psd_first_order_kernel(draws, gamma):
    """PSD surrogate E[(g0 + gamma h)(g0 + gamma h)^T] with h = sum_ell h_ell
    (the per-draw first-order gradient response).  Matches K0 - 2 gamma
    Lambda to first order; its quadratic term is NOT the true second-order
    term and must be labelled as an approximation."""
    K = 0.0
    for g0, h in draws:
        v = g0 + gamma * h.sum(axis=1)
        K = K + np.outer(v, v)
    return K / len(draws)

def kept_parameter_set(U, tol=1e-12):
    """Original parameters that survive (appear in some direction)."""
    return set(int(i) for i in range(U.shape[0]) if np.abs(U[i]).max() > tol)

def random_direction_matrix(P, n_keep, seed):
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(P, size=n_keep, replace=False))
    U = np.zeros((P, n_keep))
    for j, i in enumerate(keep):
        U[i, j] = 1.0
    return U

def topk_direction_matrix(K, n_keep):
    keep = sorted(np.argsort(-np.diag(K))[:n_keep])
    U = np.zeros((K.shape[0], n_keep))
    for j, i in enumerate(keep):
        U[i, j] = 1.0
    return U

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0

# ------------------------------------------------------- edge eviction
def hopping_gates(model, beta):
    """List of (ell, j) hopping gates present (nonzero angle) in the circuit."""
    return [(ell, j) for ell in range(model.L) for j in model.E[ell]
            if abs(beta[ell, j]) > 0]

def edge_eviction_map(model, psi0_list, beta, theta_draws, channel, gamma,
                      K_ref=None, first_order=None):
    """Distortion of the kernel when each hopping gate is removed.
    first_order = (Lam-not-used) -> here the kernel is recomputed exactly at
    gamma (cheap with the adjoint gradient).  Returns rows with
    distortion ||K_-e - K||_F / ||K||_F and the trace change."""
    if K_ref is None:
        K_ref, _ = gradient_kernel(model, psi0_list, beta, theta_draws,
                                   channel, gamma)
    nK = float(np.linalg.norm(K_ref))
    rows = []
    for (ell, j) in hopping_gates(model, beta):
        b2 = beta.copy(); b2[ell, j] = 0.0
        Ke, _ = gradient_kernel(model, psi0_list, b2, theta_draws, channel,
                                gamma)
        rows.append({"ell": ell, "edge": j,
                     "distortion": float(np.linalg.norm(Ke - K_ref) / nK)
                     if nK > 0 else np.nan,
                     "trace_change": float(np.trace(Ke) - np.trace(K_ref)),
                     "trace_ratio": float(np.trace(Ke) / np.trace(K_ref))
                     if np.trace(K_ref) > 0 else np.nan,
                     "d_pr_after": effective_dimension(Ke)["d_pr"]})
    return rows

def evict_edges(beta, edges):
    b2 = beta.copy()
    for (ell, j) in edges:
        b2[ell, j] = 0.0
    return b2

# ------------------------------------------------------------- inputs
def sector_inputs(model, n_inputs, seed):
    """Seeded random pure states in the charge sector r (normalised complex
    Gaussian superpositions over the sector basis)."""
    from cohalign_core import sector_basis
    sec = sector_basis(model.n, model.r)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_inputs):
        psi = np.zeros(model.dim, dtype=complex)
        amps = rng.normal(size=len(sec)) + 1j * rng.normal(size=len(sec))
        amps /= np.linalg.norm(amps)
        for a, s in zip(amps, sec):
            psi[s] = a
        out.append(psi)
    return out

def operating_gamma(K0, Lam, target_deg, L):
    """Per-layer gamma such that the largest predicted first-order
    degradation 2 gamma Lambda_ii / K_ii over active parameters equals
    target_deg.  Returns (gamma, gammaL, i_max)."""
    d = np.diag(K0)
    active = d > 1e-12 * d.max()
    ratio = np.where(active, np.diag(Lam) / np.where(active, d, 1.0), -np.inf)
    i_max = int(np.argmax(ratio))
    r = ratio[i_max]
    if not np.isfinite(r) or r <= 0:
        return np.nan, np.nan, i_max
    gamma = target_deg / (2.0 * r)
    return float(gamma), float(gamma * L), i_max



# --------------------------------------- exact input averaging (Haar)
def sector_indices(model):
    from cohalign_core import sector_basis
    return np.array(sector_basis(model.n, model.r))

def heisenberg_observables(model, theta, beta, channel=None, gamma=0.0):
    """Backward pass returning B = readout pulled back to the input (Heisenberg
    picture, adjoint channels included) and D[i] = dB/dtheta_i for every
    phase i = ell*n + q, all as dim x dim matrices.  g_i(x) = <x|D_i|x>,
    f(x) = <x|B|x> for pure inputs x."""
    n, L = model.n, model.L
    noisy = channel is not None and gamma > 0
    Ux_l = xy_layers(model, beta)
    dz = [z_diag(model, theta[ell]) for ell in range(L)]
    zs = z_signs(n)
    # O_ins[ell]: Heisenberg readout right after the Rz layer of layer ell
    O = model.readout
    O_ins = [None] * L
    for ell in range(L - 1, -1, -1):
        if noisy:
            O = fast_adjoint_apply(channel, O, gamma, n)
        O = Ux_l[ell].conj().T @ O @ Ux_l[ell]
        O_ins[ell] = O
        O = conj_diag(dz[ell].conj(), O)
    B = O
    def pull_back(E, ell):
        """Pull an operator sitting right after the Rz layer of layer ell
        back to the input."""
        E = conj_diag(dz[ell].conj(), E)
        for l2 in range(ell - 1, -1, -1):
            if noisy:
                E = fast_adjoint_apply(channel, E, gamma, n)
            E = Ux_l[l2].conj().T @ E @ Ux_l[l2]
            E = conj_diag(dz[l2].conj(), E)
        return E
    D = []
    for ell in range(L):
        for q in range(n):
            Zq = zs[q]
            E = 0.5j * (Zq[:, None] * O_ins[ell] - O_ins[ell] * Zq[None, :])   # (i/2)[Z_q, O_ins]
            D.append(pull_back(E, ell))
    return B, D

def haar_moments(X, Y, d):
    """E_x[<x|X|x><x|Y|x>] for Haar-random pure x in a d-dimensional space:
    (tr X tr Y + tr(X Y)) / (d (d+1))."""
    return (np.trace(X) * np.trace(Y) + np.trace(X @ Y)) / (d * (d + 1))

def haar_kernel(model, beta, theta_draws, channel=None, gamma=0.0):
    """Exact Haar average over sector-r pure inputs of the gradient Gram
    matrix, still averaged over the prior draws.  Returns (K, per-draw list
    of sector-restricted D matrices)."""
    idx = sector_indices(model); d = len(idx)
    P = model.L * model.n
    K = np.zeros((P, P))
    Ds_all = []
    for theta in theta_draws:
        B, D = heisenberg_observables(model, theta, beta, channel, gamma)
        Ds = [Di[np.ix_(idx, idx)] for Di in D]
        tr = np.array([np.trace(Di) for Di in Ds])
        M = np.array([[np.trace(Di @ Dj) for Dj in Ds] for Di in Ds])
        K += np.real(np.outer(tr, tr) + M) / (d * (d + 1))
        Ds_all.append(Ds)
    return K / len(theta_draws), Ds_all

def sector_observable(model, theta, beta, channel=None, gamma=0.0):
    """B restricted to the sector basis (d x d Hermitian)."""
    idx = sector_indices(model)
    B, _ = heisenberg_observables(model, theta, beta, channel, gamma)
    return B[np.ix_(idx, idx)]

def population_mean(B):
    d = B.shape[0]
    return float(np.real(np.trace(B)) / d)

def population_var(B):
    d = B.shape[0]
    m2 = float(np.real(haar_moments(B, B, d)))
    return m2 - population_mean(B) ** 2

def population_mse(B_student, B_teacher):
    dB = B_student - B_teacher
    d = dB.shape[0]
    return float(np.real(haar_moments(dB, dB, d)))

# ------------------------------------------- exact identities (checks)
def amp_damp_contraction_error(model, psi0, theta, beta, channel, gamma):
    """Homogeneous amplitude damping on the fixed sector r: the no-jump Kraus
    operator acts as (1 - gamma)^{r/2} on the sector, every jump leaves the
    sector for good and the projected readout ignores it, so with L noise
    slots g(gamma) = (1 - gamma)^{rL} g(0) exactly (and Lambda = rL K(0)).
    Returns the relative deviation of the noisy gradient from that law."""
    g0 = all_gradients(model, psi0, theta, beta)
    gg = all_gradients(model, psi0, theta, beta, channel, gamma)
    pred = (1.0 - gamma) ** (model.r * model.L) * g0
    return float(np.abs(gg - pred).max() / max(np.abs(g0).max(), 1e-30))

def gate_exactly_free(model, beta, edge, psi_list, theta_draws, channel=None, gamma=0.0):
    """max |f_{-e} - f| over inputs and draws: zero to machine precision
    means the gate is outside the readout light cone and exactly free."""
    b2 = evict_edges(beta, [edge])
    worst = 0.0
    for th in theta_draws:
        for x in psi_list:
            worst = max(worst, abs(output_from(model, x, th, b2, channel, gamma)
                                   - output_from(model, x, th, beta, channel, gamma)))
    return worst
