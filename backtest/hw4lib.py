"""Development library for HW4: data, date-aware snapshots, and the three evaluation tests."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

D = "data/"
C = pd.read_csv(D + "companies.csv", dtype=str, keep_default_na=False)
MI = pd.read_csv(D + "manager_info.csv", dtype={"manager_id": str})
H = pd.read_csv(D + "holdings.csv", dtype={"manager_id": str, "stock_id": str})
F = pd.read_csv(D + "filings.csv", dtype={"manager_id": str})
E = pd.read_parquet("external.parquet")

MGR = MI.manager_id.tolist()
STK = C.stock_id.tolist()
mi = {m: i for i, m in enumerate(MGR)}
si = {s: i for i, s in enumerate(STK)}
NM, NS = len(MGR), len(STK)
STATUS = C.status.values
LIST = C.listing_date.values
QS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]

H["mi"] = H.manager_id.map(mi)
H["si"] = H.stock_id.map(si)
# portfolio weight of each position inside the 197-stock universe, per manager-quarter
H["w"] = H.value_usd / H.groupby(["manager_id", "quarter_end"]).value_usd.transform("sum")
FILED = {q: set(F[F.quarter_end == q].manager_id.map(mi)) for q in QS}


def snapshot(D_date):
    """Holdings public by D_date (inclusive of filing_date <= D_date). Returns dict q -> (binary NMxNS, weight NMxNS)."""
    out = {}
    h = H[H.filing_date <= D_date]
    for q in QS:
        hq = h[h.quarter_end == q]
        B = np.zeros((NM, NS)); W = np.zeros((NM, NS))
        B[hq.mi.values, hq.si.values] = 1.0
        W[hq.mi.values, hq.si.values] = hq.w.values
        out[q] = (B, W, len(hq) > 0)
    return out


def truth(q):
    """Full (evaluation-side) binary holdings at quarter q, ignoring filing dates."""
    hq = H[H.quarter_end == q]
    B = np.zeros((NM, NS)); B[hq.mi.values, hq.si.values] = 1.0
    return B


TRUTH = {q: truth(q) for q in QS}


def cos_matrix(U, V):
    Un = U / np.linalg.norm(U, axis=1, keepdims=True)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    return Un @ Vn.T


def auc_scores(score, y):
    """AUC of score vs binary y (ties = 1/2). Returns nan if one class missing."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ----------------------------------------------------------------------------- Test 1 / Test 2
def test12(S, stock_ids, eval_q, min_holders=3, groups=None):
    """S: NMxNS score matrix (cosines). stock_ids: list of stock indices. eval_q: dict stock index -> eval quarter.
    Returns (mean AUC over listings, mean pair score, n listings used)."""
    aucs, held = {}, {}
    for s in stock_ids:
        q = eval_q[s]
        filers = np.array(sorted(FILED[q]))
        y = TRUTH[q][filers, s]
        if y.sum() < min_holders:
            continue
        aucs[s] = auc_scores(S[filers, s], y)
        held[s] = (q, set(filers[y == 1]), set(filers))
    t1 = float(np.nanmean(list(aucs.values()))) if aucs else np.nan
    ls = sorted(held)
    pair_scores = []
    for a in range(len(ls)):
        for b in range(a + 1, len(ls)):
            A, B = ls[a], ls[b]
            if held[A][0] != held[B][0]:
                continue
            if groups is not None and groups[A] != groups[B]:
                continue
            both = held[A][2] & held[B][2]
            IA = sorted((held[A][1] - held[B][1]) & both)
            IB = sorted((held[B][1] - held[A][1]) & both)
            if not IA or not IB:
                continue
            m = S[IA, A][:, None] + S[IB, B][None, :]
            x = S[IA, B][:, None] + S[IB, A][None, :]
            pair_scores.append(((m > x).mean() + 0.5 * (m == x).mean()))
    t2 = float(np.mean(pair_scores)) if pair_scores else np.nan
    return t1, t2, len(aucs)


# ----------------------------------------------------------------------------- Test 3
def test3(S, cand, base_q, tgt_q, min_new=3):
    """cand: stock indices already trading at base_q. S: NMxNS scores. Returns mean over investors of group-mean AUC."""
    base, tgt = TRUTH[base_q], TRUTH[tgt_q]
    filers = np.array(sorted(FILED[tgt_q] & FILED[base_q]))
    cand = np.array(cand)
    new = (tgt[np.ix_(filers, cand)] * (1 - base[np.ix_(filers, cand)])).sum(0)
    keep = cand[new >= min_new]
    pop = base[:, keep].sum(0)                       # popularity = number of the 200 investors holding at base
    order = np.argsort(pop, kind="stable")
    groups = np.array_split(keep[order], 4)
    per_inv = []
    for i in filers:
        g_aucs = []
        for g in groups:
            g = g[base[i, g] == 0]                   # only stocks not held at base
            if len(g) < 3:
                continue
            a = auc_scores(S[i, g], tgt[i, g])
            if not np.isnan(a):
                g_aucs.append(a)
        if g_aucs:
            per_inv.append(np.mean(g_aucs))
    return float(np.mean(per_inv)), len(keep), len(per_inv)
