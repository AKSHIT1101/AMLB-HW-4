"""Structured 16-d construction.
 investor u_i = [ c , p_i , sqrt(1-c^2-p_i^2) * qhat_i (14) ]      c: constant (popularity axis), p_i: IPO appetite
 stock    v_s = [ r_s , rho*1[IPO] , sqrt(1-r_s^2-rho^2) * what_s (14) ]   r_s: popularity, what_s: interaction direction
"""
import numpy as np

def unit(A): return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)

def svd_fixed(A, k):
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    sg = np.sign(u[np.argmax(np.abs(u), 0), np.arange(u.shape[1])]); sg[sg == 0] = 1
    return (u * sg)[:, :k], s[:k]

def build(Y, hist, typ, cold, Sim, P):
    """Y: (NM x |hist|) history targets; hist: stock indices of history columns; typ: (NS,) 0 established / 1 IPO type;
    cold: stock indices to place from text alone; Sim: (NS x NS) similarity; P: params dict.
    Returns U (NM x 16), V (NS x 16) with rows for hist+cold filled (others tiny)."""
    NM = Y.shape[0]; NS = len(typ); kd = P.get("kd", 14)
    ty = typ[hist]
    base = {t: (Y[:, ty == t].mean(1) if (ty == t).any() else Y.mean(1)) for t in (0, 1)}
    R = np.stack([Y[:, j] - base[ty[j]] for j in range(len(hist))], 1)          # interaction residual columns
    U, S = svd_fixed(R, kd)
    a, b = P["a"], P["b"]
    Q = unit(U * S ** a)                                                      # investor interaction direction
    # history stocks: own residual column folded in
    W = unit((R.T @ U) * S ** (b - 1))
    # popularity axis
    pop = Y.mean(0); mu, sd = pop.mean(), pop.std() + 1e-12
    r_hist = P["theta"] * np.tanh(P["tb"] * (pop - mu) / sd)
    # cold stocks: neighbour-kernel average of residual columns
    Wc, rc = [], []
    for s in cold:
        sims = Sim[s, hist]; nn = np.argsort(-sims)[:P["kn"]]
        w = np.exp((sims[nn] - sims[nn].max()) / P["tau"]); w /= w.sum()
        res = R[:, nn] @ w
        Wc.append(unit((res @ U) * S ** (b - 1)))
        rc.append(r_hist[ty == typ[s]].mean() if (ty == typ[s]).any() else 0.0)
    idx = np.concatenate([hist, np.asarray(cold, int)]).astype(int)
    Wall = np.vstack([W] + ([np.array(Wc)] if len(cold) else []))
    rall = np.concatenate([r_hist, np.array(rc)]) if len(cold) else r_hist
    rho = P["rho"] * (typ[idx] == 1)
    comp = np.sqrt(np.clip(1 - rall ** 2 - rho ** 2, 1e-6, None))
    V = np.full((NS, 16), 1e-6)
    V[idx, :2 + kd] = np.hstack([rall[:, None], rho[:, None], comp[:, None] * Wall])
    # investors
    ab = base[1] - base[1].mean(); z = ab / (ab.std() + 1e-12)
    p = P["pmax"] * np.tanh(z / P["pscale"])
    c = P["c"]
    g = np.sqrt(np.clip(1 - c ** 2 - p ** 2, 1e-6, None))
    Uf = np.zeros((NM, 16)); Uf[:, :2 + kd] = np.hstack([np.full((NM, 1), c), p[:, None], g[:, None] * Q])
    return Uf, V

DEFAULT = dict(a=0.5, b=0.5, theta=1.0, tb=0.5, kn=50, tau=0.3, rho=0.4, pmax=0.6, pscale=1.0, c=0.5)
