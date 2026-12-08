import numpy as np
from hw4lib import *

EI = E.set_index(["stock_id", "roles"], drop=False)

def pick_docs(mode):
    """mode 'final': established->annual_final, IPOs->prospectus.  'backtest': established->annual_backtest."""
    rows = {}
    for r in E.itertuples():
        roles = r.roles.split(",")
        if r.status == "established":
            want = "annual_final" if mode == "final" else "annual_backtest"
            if want in roles: rows[r.stock_id] = r
        elif "prospectus" in roles:
            rows[r.stock_id] = r
    return rows

def text_matrix(mode, models=("bge", "mpnet", "e5")):
    docs = pick_docs(mode)
    blocks = []
    for m in models:
        X = np.zeros((NS, len(E[f"emb_{m}"].iloc[0])))
        typ = np.zeros(NS, dtype=int)
        for s, r in docs.items():
            X[si[s]] = getattr(r, f"emb_{m}"); typ[si[s]] = 0 if STATUS[si[s]] == "established" else 1
        for t in (0, 1):                       # centre each document type on its own mean (S-1 vs 10-K style gap)
            idx = typ == t
            X[idx] -= X[idx].mean(0)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        blocks.append(X)
    return np.hstack(blocks) / np.sqrt(len(models))

def pca_scores(X, d, whiten=0.5):
    Xc = X - X.mean(0)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    # deterministic signs
    sg = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(1)]); vt = vt * sg[:, None]
    Z = Xc @ vt[:d].T
    sc = (s[:d] / np.sqrt(NS)) ** whiten      # whiten=0: raw PC scores, 1: unit variance
    return Z / (sc * (s[0] / np.sqrt(NS)) ** (1 - whiten)) if whiten < 1 else Z / (s[:d] / np.sqrt(NS))

SICR = E.drop_duplicates("stock_id").set_index("stock_id").reindex(STK)
SIC = SICR.sic.fillna("").values
def sic_matrix(levels=(2,), min_count=2):
    cols = []
    for L in levels:
        keys = np.array([x[:L] for x in SIC]); u, cnt = np.unique(keys, return_counts=True)
        for g, c in zip(u, cnt):
            if c >= min_count and g != "":
                cols.append((keys == g).astype(float))
    return np.array(cols).T if cols else np.zeros((NS, 0))

def flags():
    ipo = np.isin(STATUS, ["ipo_2025H2", "ipo_2026"]).astype(float)
    usst = SICR.business_state.fillna("").str.fullmatch(r"[A-Z]{2}").astype(float).values   # crude US/foreign indicator
    foreign = 1 - usst
    return np.column_stack([ipo, foreign])

def build_targets(D_date, rec=(0.1, 0.2, 0.3, 0.4)):
    """History stocks = those with a public holding at D_date. Soft label = recency-weighted share of valid quarters held."""
    snap = snapshot(D_date)
    filed_by = {q: set(F[(F.quarter_end == q) & (pd.to_datetime(F.filing_date) <= pd.Timestamp(D_date))].manager_id.map(mi)) for q in QS}
    num = np.zeros((NM, NS)); den = np.zeros((NM, NS)); ever = np.zeros(NS)
    for k, q in enumerate(QS):
        B, W, has = snap[q]
        if not has: continue
        fm = np.zeros(NM); fm[list(filed_by[q])] = 1
        trading = np.array([(LIST[s] == "" or LIST[s] <= q) for s in range(NS)], dtype=float)
        valid = fm[:, None] * trading[None, :]
        num += rec[k] * B * valid; den += rec[k] * valid; ever += B.sum(0)
    hist = np.where(ever > 0)[0]
    Y = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    M = (den > 0).astype(float)
    return hist, Y[:, hist], M[:, hist]
