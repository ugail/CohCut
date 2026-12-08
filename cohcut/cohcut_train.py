"""
cohcut_train.py -- downstream validation of kernel-based compression.

A U(1)-compatible teacher-student regression task inside the charge sector:
inputs are seeded random sector states, targets are the noiseless readout
of a hidden teacher circuit (same architecture and hopping background, a
hidden phase vector drawn from a wider box), and the student is the same
architecture in the lossless relative-phase coordinates, optionally
compressed by an orthonormal direction matrix U:

    theta = A U phi,        f(x; phi) = Tr( O_B  rho_L(x; theta) ),

trained under the noise channel at the operating strength with exact
expectation values (density-matrix simulation) and exact gradients from
the adjoint method, so every variant sees identical optimiser noise:
the same input set, the same initial phases and the same Adam schedule.
"""
import time
import numpy as np
from cohcut_kernel import (all_gradients, output_from, sector_inputs,
                            relative_phase_basis, evict_edges, gauge_fix,
                            sector_observable, population_mse, population_var,
                            population_mean)

# ------------------------------------------------------------- the task
def make_task(model, beta, n_train, n_test, input_seed, teacher_seed,
              teacher_width=0.5):
    """Inputs, teacher phases and noiseless targets."""
    rng = np.random.default_rng(teacher_seed)
    theta_star = rng.uniform(-teacher_width, teacher_width,
                             size=(model.L, model.n))
    X_train = sector_inputs(model, n_train, input_seed)
    X_test = sector_inputs(model, n_test, input_seed + 1)
    y_train = np.array([output_from(model, x, theta_star, beta)
                        for x in X_train])
    y_test = np.array([output_from(model, x, theta_star, beta)
                       for x in X_test])
    B_teacher = sector_observable(model, theta_star, beta)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train,
            "y_test": y_test, "theta_star": theta_star,
            "y_train_var": float(np.var(y_train)),
            "y_test_var": float(np.var(y_test)),
            "B_teacher": B_teacher,
            "pop_mean": population_mean(B_teacher),
            "pop_var": population_var(B_teacher)}

# ------------------------------------------------ compressed parametrisation
class Student:
    """theta = A U phi.  U = None means the full model in the relative-phase
    coordinates (lossless); U with fewer columns is a compressed model."""
    def __init__(self, model, beta, A, U=None):
        self.model, self.beta = model, beta
        self.A = A
        self.U = np.eye(A.shape[1]) if U is None else U
        self.M = A @ self.U            # P x P'
        self.n_params = self.M.shape[1]

    def theta(self, phi):
        return (self.M @ phi).reshape(self.model.L, self.model.n)

    def value(self, phi, x, channel=None, gamma=0.0):
        return output_from(self.model, x, self.theta(phi), self.beta,
                           channel, gamma)

    def loss_and_grad(self, phi, X, y, channel=None, gamma=0.0):
        th = self.theta(phi)
        loss = 0.0
        g_phi = np.zeros(self.n_params)
        for x, yt in zip(X, y):
            g_th, f = all_gradients(self.model, x, th, self.beta, channel,
                                    gamma, return_value=True)
            res = f - yt
            loss += 0.5 * res * res
            g_phi += res * (self.M.T @ g_th.ravel())
        return loss / len(X), g_phi / len(X)

    def mse(self, phi, X, y, channel=None, gamma=0.0):
        preds = np.array([self.value(phi, x, channel, gamma) for x in X])
        return float(np.mean((preds - y) ** 2))

def initial_phi(student, theta_init):
    """Function-preserving transfer of the small-box draw into the
    relative-phase coordinates, phi_0 = U^T A^T gauge_fix(theta_init).
    gauge_fix pushes common edge phases forward layer by layer so the
    full relative-coordinate student starts at exactly the same function as
    the raw draw (A A^T gauge_fix(theta) = gauge_fix(theta)); a compressed
    student then applies its own projection U^T within that space."""
    theta_gf = gauge_fix(student.model, theta_init)
    return student.U.T @ (student.A.T @ theta_gf.ravel())

def population_risk(student, phi, task, channel=None, gamma=0.0):
    """Exact Haar-population test risk of the student against the noiseless
    teacher, relative to the population target variance."""
    B = sector_observable(student.model, student.theta(phi), student.beta, channel, gamma)
    return population_mse(B, task["B_teacher"]) / max(task["pop_var"], 1e-30)

# ---------------------------------------------------------------- Adam
def train_adam(student, task, channel, gamma, theta_init, steps=150,
               lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8,
               eval_every=10):
    """Exact-gradient Adam under noise.  Returns the history and the final
    noisy / noiseless test errors, normalised by the target variance."""
    phi = initial_phi(student, theta_init)
    m = np.zeros_like(phi); v = np.zeros_like(phi)
    hist = []
    t0 = time.time()
    X, y = task["X_train"], task["y_train"]
    for t in range(1, steps + 1):
        loss, g = student.loss_and_grad(phi, X, y, channel, gamma)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mhat = m / (1 - beta1 ** t); vhat = v / (1 - beta2 ** t)
        phi = phi - lr * mhat / (np.sqrt(vhat) + eps)
        rec = {"step": t, "train_loss": float(loss),
               "grad_norm": float(np.linalg.norm(g))}
        if t % eval_every == 0 or t == steps:
            rec["test_mse_noisy"] = student.mse(phi, task["X_test"],
                                                task["y_test"], channel, gamma)
            rec["pop_rel_noisy"] = population_risk(student, phi, task, channel, gamma)
        hist.append(rec)
    out = {"phi": phi, "history": hist,
           "final_train_loss": float(hist[-1]["train_loss"]),
           "test_mse_noisy": student.mse(phi, task["X_test"], task["y_test"],
                                         channel, gamma),
           "test_mse_noiseless": student.mse(phi, task["X_test"],
                                             task["y_test"], None, 0.0),
           "n_params": student.n_params,
           "wall_seconds": time.time() - t0}
    out["test_rel_noisy"] = out["test_mse_noisy"] / max(task["y_test_var"], 1e-30)
    out["test_rel_noiseless"] = out["test_mse_noiseless"] / max(task["y_test_var"], 1e-30)
    out["pop_rel_noisy"] = population_risk(student, phi, task, channel, gamma)
    out["pop_rel_noiseless"] = population_risk(student, phi, task, None, 0.0)
    pops = [h["pop_rel_noisy"] for h in hist if "pop_rel_noisy" in h]
    out["pop_rel_noisy_best_checkpoint"] = float(min(pops)) if pops else np.nan
    out["train_loss_last10_drop"] = float(hist[-10]["train_loss"] - hist[-1]["train_loss"]) if len(hist) >= 10 else np.nan
    return out

# ------------------------------------------------------------ variants
def build_variants(model, beta, A, labels, n_keep, K_rel_aware, K_rel_blind,
                   evict_rank, seed, greedy_fn, random_fn, topk_fn):
    """Direction matrices (and hopping backgrounds) for the matched-count
    variants at n_keep surviving knobs.

    aware  : greedy prune/merge (equal-weight signed ties) on the noise-aware
             kernel K_rel(gamma_op)
    aware_w: the same with optimally weighted pairwise ties
    blind  : greedy prune/merge on the noiseless kernel K_rel(0)
    topk  : keep the n_keep gates of largest noiseless capacity, no merges
    random: a random subset of n_keep gates (seed-dependent)
    evict : remove the (n_gates - n_keep) hopping gates of lowest distortion
            and keep the remaining gates' knobs (two-qubit gates removed)
    """
    n_gates = A.shape[1]
    out = {}
    ra = greedy_fn(K_rel_aware, n_keep); rb = greedy_fn(K_rel_blind, n_keep)
    rw = greedy_fn(K_rel_aware, n_keep, merge_rule="weighted")
    out["aware"] = {"U": ra["U"], "beta": beta, "groups": ra["groups"]}
    out["aware_w"] = {"U": rw["U"], "beta": beta, "groups": rw["groups"]}
    out["blind"] = {"U": rb["U"], "beta": beta, "groups": rb["groups"]}
    out["topk"] = {"U": topk_fn(K_rel_blind, n_keep), "beta": beta}
    out["random"] = {"U": random_fn(n_gates, n_keep, seed), "beta": beta}
    n_remove = n_gates - n_keep
    removed = [labels[i] for i in evict_rank[:n_remove]]
    kept = [i for i in range(n_gates) if labels[i] not in removed]
    U = np.zeros((n_gates, len(kept)))
    for j, i in enumerate(kept):
        U[i, j] = 1.0
    out["evict"] = {"U": U, "beta": evict_edges(beta, removed),
                    "removed_gates": removed}
    return out

def count_hopping_gates(model, beta):
    return sum(1 for ell in range(model.L) for j in model.E[ell]
               if abs(beta[ell, j]) > 0)
