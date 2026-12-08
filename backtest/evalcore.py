import numpy as np
from feats import *
from core import *
typ = np.array([0 if STATUS[s] == "established" else 1 for s in range(NS)])
EST = [i for i in range(NS) if STATUS[i] == "established"]

def make_sim(mode, w_sic=0.4, w_same=0.15, models=("bge", "mpnet", "e5")):
    T = text_matrix(mode, models); s2 = sic_matrix((2,))
    return T @ T.T + w_sic * (s2 @ s2.T) + w_same * (typ[:, None] == typ[None, :])

def fill(Y, M):
    Yf = Y.copy()
    for j in range(Y.shape[1]):
        o = M[:, j] > 0
        Yf[~o, j] = Y[o, j].mean() if o.any() else 0.0
    return Yf

def lso_core(P, Sim, rec=(1, 1, 1, 1), folds=4, seeds=(1, 2, 3, 4, 5, 6)):
    hist, Y, M = build_targets("2026-03-02", rec)
    out = []
    for sd in seeds:
        rng = np.random.default_rng(sd); perm = rng.permutation(len(hist)); fid = np.empty(len(hist), int); fid[perm] = np.arange(len(hist)) % folds
        Sfull = np.zeros((NM, NS)); grp = {}
        for f in range(folds):
            tr = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            for s_ in hist[te]: grp[int(s_)] = f
            U, V = build(Y[:, tr], hist[tr], typ, hist[te], Sim, P)
            Sfull[:, hist[te]] = cos_matrix(U, V[hist[te]])
        ipo = [int(s) for s in hist if STATUS[s] == "ipo_2025H2"]; est = [int(s) for s in hist if STATUS[s] == "established"]
        eq = {s: ("2025-09-30" if LIST[s] <= "2025-09-30" else "2025-12-31") for s in ipo}
        r1 = test12(Sfull, ipo, eq, groups=grp); r2 = test12(Sfull, est, {s: "2025-12-31" for s in est}, groups=grp)
        out.append([r1[0], r1[1], r2[0], r2[1]])
    o = np.mean(out, 0)
    return dict(ipo_t1=o[0], ipo_t2=o[1], est_t1=o[2], est_t2=o[3])

FOLDS3 = [("2025-05-31", "2025-03-31", "2025-09-30"), ("2025-08-31", "2025-06-30", "2025-12-31")]
def t3_core(P, Sim, rec=(1, 1, 1, 1)):
    res = []
    for D_, bq, tq in FOLDS3:
        hist, Y, M = build_targets(D_, rec)
        U, V = build(Y, hist, typ, [], Sim, P)
        res.append(test3(cos_matrix(U, V), EST, bq, tq)[0])
    return res

GROUPS = [("2025-07-01", "2025-07-01", "2025-08-31"), ("2025-09-01", "2025-09-01", "2025-10-31"), ("2025-11-13", "2025-11-01", "2025-12-31")]
def time_core(P, Sim, rec=(1, 1, 1, 1)):
    rows = []
    for D_, lo, hi in GROUPS:
        hist, Y, M = build_targets(D_, rec); Yf = fill(Y, M)
        stocks = [s for s in range(NS) if STATUS[s] == "ipo_2025H2" and lo <= LIST[s] <= hi]
        U, V = build(Yf, hist, typ, stocks, Sim, P)
        Sc = np.zeros((NM, NS)); Sc[:, stocks] = cos_matrix(U, V[stocks])
        eq = {s: ("2025-09-30" if LIST[s] <= "2025-09-30" else "2025-12-31") for s in stocks}
        t1, t2, n = test12(Sc, stocks, eq); rows.append((n, t1, t2))
    return rows

def fmt_all(P, Sim_f, Sim_b, rec=(1, 1, 1, 1)):
    l = lso_core(P, Sim_f, rec); t3 = t3_core(P, Sim_b, rec); tt = time_core(P, Sim_b, rec)
    tt_s = " ".join(f"[{n}:{a:.2f}/{b:.2f}]" for n, a, b in tt)
    return (f"LSO IPO T1={l['ipo_t1']:.3f} T2={l['ipo_t2']:.3f} | EST T1={l['est_t1']:.3f} T2={l['est_t2']:.3f} || "
            f"T3 time={np.mean(t3):.4f} {np.round(t3,3)} || time-ordered(n:T1/T2) {tt_s}")

def targets_upto(D_date, maxq, rec=(1,1,1,1)):
    snap = snapshot(D_date)
    filed_by = {q: set(F[(F.quarter_end == q) & (pd.to_datetime(F.filing_date) <= pd.Timestamp(D_date))].manager_id.map(mi)) for q in QS}
    num = np.zeros((NM, NS)); den = np.zeros((NM, NS)); ever = np.zeros(NS)
    for k, q in enumerate(QS):
        if q > maxq: continue
        B, W, has = snap[q]
        if not has: continue
        fm = np.zeros(NM); fm[list(filed_by[q])] = 1
        trading = np.array([(LIST[s] == "" or LIST[s] <= q) for s in range(NS)], dtype=float)
        valid = fm[:, None] * trading[None, :]
        num += rec[k] * B * valid; den += rec[k] * valid; ever += B.sum(0)
    hist = np.where(ever > 0)[0]
    Y = np.divide(num, den, out=np.zeros_like(num), where=den > 0); M = (den > 0).astype(float)
    return hist, Y[:, hist], M[:, hist]

def t3b_core(P, Sim, rec=(1, 1, 1, 1)):
    """base Q3 2025 -> target Q4 2025; candidates = established + H2 IPOs trading at Q3 (use Q3-only rows, all Q3 filings in)."""
    hist, Y, M = targets_upto("2026-02-20", "2025-09-30", rec); Yf = fill(Y, M)
    U, V = build(Yf, hist, typ, [], Sim, P)
    cand = [s for s in range(NS) if (STATUS[s] == "established") or (STATUS[s] == "ipo_2025H2" and LIST[s] <= "2025-09-30" and s in set(hist))]
    return test3(cos_matrix(U, V), cand, "2025-09-30", "2025-12-31")[0]
