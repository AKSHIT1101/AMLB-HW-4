#!/usr/bin/env python3
"""make_vectors.py - build the 16-d stock and investor tables for HW4 (offline, deterministic).

Inputs : data/{companies,holdings,filings,manager_info}.csv and external.parquet (next to this file)
Outputs: stocks.csv, managers.csv  (same folder; override with --out-dir)

Construction (see design.md):
  history stocks (any 13F holding public by 2026-03-02)  -> factor the investor x stock holdings matrix
  cold stocks (no holdings: 2026 listings and unheld 2025H2 listings) -> placed from prospectus text + SIC
  investor u_i = [ c , p_i , sqrt(1-c^2-p_i^2) * q_i (14) ]            c constant, p_i = IPO appetite
  stock    v_s = [ r_s , rho*1[recent IPO] , sqrt(1-r_s^2-rho^2) * w_s (14) ]   r_s = popularity
Pure numpy/pandas/pyarrow: no random numbers, no model downloads (embeddings are stored in external.parquet).
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = "2026-03-02"                       # holdings and documents must be public by this date
QS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
MODELS = ("bge", "mpnet", "e5")

PARAMS = dict(
    kd=14,          # interaction dimensions (+ 2 structural axes = 16)
    a=0.5, b=0.5,   # singular-value exponents for investor / stock interaction vectors
    c=0.6,          # constant investor loading on the popularity axis (cancels in Tests 1-2)
    theta=0.5, tb=0.5,        # popularity axis: r_s = theta * tanh(tb * z_s)
    rho=0.85,       # constant loading of every recent-IPO stock on the appetite axis (cancels in Test 2)
    pmax=0.6, pscale=1.0,     # appetite axis: p_i = pmax * tanh(z_i / pscale)
    kn=50, tau=0.3,           # cold-start neighbour kernel: 50 nearest stocks, softmax temperature 0.3
    w_sic=0.4, w_same=0.15,   # similarity = text cosine + w_sic*[same SIC2] + w_same*[same stock type]
)


# ----------------------------------------------------------------------------- data
def load(data_dir, parquet):
    comp = pd.read_csv(os.path.join(data_dir, "companies.csv"), dtype=str, keep_default_na=False)
    hold = pd.read_csv(os.path.join(data_dir, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    fil = pd.read_csv(os.path.join(data_dir, "filings.csv"), dtype={"manager_id": str})
    mgr = pd.read_csv(os.path.join(data_dir, "manager_info.csv"), dtype={"manager_id": str})
    ext = pd.read_parquet(parquet)
    return comp, hold, fil, mgr, ext


def check_cutoffs(comp, ext):
    """Fail loudly if any external document breaks a cutoff.
    * every document must precede 2026-03-02, EXCEPT a 2026 listing's own prospectus, which the handout allows
      ("information about that company published before its IPO") and which must precede that listing date;
    * a prospectus must always be filed strictly before its company's listing date."""
    lst = comp.set_index("stock_id").listing_date; stat = comp.set_index("stock_id").status
    for r in ext.itertuples():
        roles = r.roles.split(",")
        if "prospectus" in roles:
            assert r.filing_date < lst[r.stock_id], f"{r.stock_id}: prospectus not before listing"
            if stat[r.stock_id] != "ipo_2026":
                assert r.filing_date <= CUTOFF, f"{r.stock_id}: prospectus filed after cutoff"
        else:
            assert r.filing_date <= CUTOFF, f"{r.stock_id}: document filed {r.filing_date} after cutoff"


# ----------------------------------------------------------------------------- stock side
def doc_rows(ext, status, mode="final"):
    """One document per stock: established -> annual report; IPO -> pre-listing prospectus."""
    out = {}
    for r in ext.itertuples():
        roles = r.roles.split(",")
        if status[r.stock_id] == "established":
            if ("annual_final" if mode == "final" else "annual_backtest") in roles:
                out[r.stock_id] = r
        elif "prospectus" in roles:
            out[r.stock_id] = r
    return out


def text_matrix(stocks, status, ext, mode="final", models=MODELS):
    """Concatenated, doc-type-centred, L2-normalised embeddings (annual reports and prospectuses centred separately)."""
    docs = doc_rows(ext, status, mode)
    ns = len(stocks); typ = np.array([0 if status[s] == "established" else 1 for s in stocks])
    blocks = []
    for m in models:
        d = len(getattr(next(iter(docs.values())), f"emb_{m}"))
        X = np.zeros((ns, d))
        for i, s in enumerate(stocks):
            X[i] = np.asarray(getattr(docs[s], f"emb_{m}"), dtype=np.float64)
        for t in (0, 1):
            X[typ == t] -= X[typ == t].mean(0)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        blocks.append(X)
    return np.hstack(blocks) / np.sqrt(len(models))


def sic2_onehot(stocks, ext, min_count=2):
    sic = ext.drop_duplicates("stock_id").set_index("stock_id").sic.reindex(stocks).fillna("").astype(str).values
    keys = np.array([x[:2] for x in sic])
    cols = [(keys == g).astype(float) for g in np.unique(keys) if g != "" and (keys == g).sum() >= min_count]
    return np.array(cols).T


def similarity(stocks, status, ext, P, mode="final"):
    T = text_matrix(stocks, status, ext, mode)
    S2 = sic2_onehot(stocks, ext)
    typ = np.array([0 if status[s] == "established" else 1 for s in stocks])
    return T @ T.T + P["w_sic"] * (S2 @ S2.T) + P["w_same"] * (typ[:, None] == typ[None, :])


# ----------------------------------------------------------------------------- holdings side
def targets(comp, hold, fil, mgr, cutoff=CUTOFF, max_quarter=None):
    """Y[i,j] = share of the quarters in which investor i held stock j, counting only quarters in which
    i had filed by `cutoff` and j was trading. Returns (Y over all stocks, history stock indices)."""
    mids, sids = mgr.manager_id.tolist(), comp.stock_id.tolist()
    mi = {m: i for i, m in enumerate(mids)}; si = {s: i for i, s in enumerate(sids)}
    lst = comp.listing_date.values
    num = np.zeros((len(mids), len(sids))); den = np.zeros_like(num); ever = np.zeros(len(sids))
    h = hold[hold.filing_date <= cutoff]; f = fil[fil.filing_date <= cutoff]
    for q in QS:
        if max_quarter and q > max_quarter:
            continue
        hq = h[h.quarter_end == q]
        if len(hq) == 0:
            continue
        B = np.zeros_like(num); B[hq.manager_id.map(mi).values, hq.stock_id.map(si).values] = 1.0
        filed = np.zeros(len(mids)); filed[f[f.quarter_end == q].manager_id.map(mi).dropna().astype(int).values] = 1.0
        trading = np.array([(l == "" or l <= q) for l in lst], dtype=float)
        valid = filed[:, None] * trading[None, :]
        num += B * valid; den += valid; ever += B.sum(0)
    Y = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return Y, np.where(ever > 0)[0], (den > 0).astype(float)


# ----------------------------------------------------------------------------- the construction
def _unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


def _svd(A, k):
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    sg = np.sign(u[np.argmax(np.abs(u), 0), np.arange(u.shape[1])]); sg[sg == 0] = 1.0   # fixed sign convention
    return (u * sg)[:, :k], s[:k]


def build(Yh, hist, typ, cold, Sim, P):
    """Yh: investors x history-stocks targets. Returns U (investors x 16) and V (all stocks x 16)."""
    nm, ns, kd = Yh.shape[0], len(typ), P["kd"]
    ty = typ[hist]
    base = {t: (Yh[:, ty == t].mean(1) if (ty == t).any() else Yh.mean(1)) for t in (0, 1)}
    R = np.stack([Yh[:, j] - base[ty[j]] for j in range(len(hist))], 1)    # residual after removing the type-level mean
    U, S = _svd(R, kd)
    Q = _unit(U * S ** P["a"])                                              # investor interaction directions
    W = _unit((R.T @ U) * S ** (P["b"] - 1))                                # history stocks: fold own column in
    pop = Yh.mean(0)
    r_hist = P["theta"] * np.tanh(P["tb"] * (pop - pop.mean()) / (pop.std() + 1e-12))
    Wc, rc = [], []
    for s in cold:                                                          # cold stocks: kernel average of neighbours
        sims = Sim[s, hist]; nn = np.argsort(-sims, kind="stable")[:P["kn"]]
        w = np.exp((sims[nn] - sims[nn].max()) / P["tau"]); w /= w.sum()
        Wc.append(_unit(((R[:, nn] @ w) @ U) * S ** (P["b"] - 1)))
        rc.append(r_hist[ty == typ[s]].mean() if (ty == typ[s]).any() else 0.0)
    idx = np.concatenate([hist, np.asarray(cold, int)]).astype(int)
    Wall = np.vstack([W] + ([np.array(Wc)] if len(cold) else []))
    rall = np.concatenate([r_hist, np.array(rc)]) if len(cold) else r_hist
    rho = P["rho"] * (typ[idx] == 1)
    comp = np.sqrt(np.clip(1 - rall ** 2 - rho ** 2, 1e-6, None))
    V = np.full((ns, 16), 1e-6)
    V[idx, :2 + kd] = np.hstack([rall[:, None], rho[:, None], comp[:, None] * Wall])
    ab = base[1] - base[1].mean(); z = ab / (ab.std() + 1e-12)               # investor appetite for recent IPOs
    p = P["pmax"] * np.tanh(z / P["pscale"])
    g = np.sqrt(np.clip(1 - P["c"] ** 2 - p ** 2, 1e-6, None))
    Uf = np.zeros((nm, 16)); Uf[:, :2 + kd] = np.hstack([np.full((nm, 1), P["c"]), p[:, None], g[:, None] * Q])
    return Uf, V


def make_tables(data_dir, parquet, P=PARAMS):
    comp, hold, fil, mgr, ext = load(data_dir, parquet)
    check_cutoffs(comp, ext)
    stocks = comp.stock_id.tolist(); status = dict(zip(comp.stock_id, comp.status))
    typ = np.array([0 if status[s] == "established" else 1 for s in stocks])
    Y, hist, _ = targets(comp, hold, fil, mgr)
    cold = [i for i in range(len(stocks)) if i not in set(hist.tolist())]
    Sim = similarity(stocks, status, ext, P, "final")
    U, V = build(Y[:, hist], hist, typ, cold, Sim, P)
    cols = [f"d{j}" for j in range(1, 17)]
    st = pd.DataFrame(V, columns=cols); st.insert(0, "stock_id", stocks)
    mg = pd.DataFrame(U, columns=cols); mg.insert(0, "manager_id", mgr.manager_id.tolist())
    return st, mg, dict(n_hist=len(hist), n_cold=len(cold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--parquet", default=os.path.join(HERE, "external.parquet"))
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()
    st, mg, info = make_tables(a.data_dir, a.parquet)
    st.to_csv(os.path.join(a.out_dir, "stocks.csv"), index=False, float_format="%.12g")
    mg.to_csv(os.path.join(a.out_dir, "managers.csv"), index=False, float_format="%.12g")
    print(f"wrote stocks.csv ({len(st)} rows) and managers.csv ({len(mg)} rows); "
          f"{info['n_hist']} stocks from holdings, {info['n_cold']} placed from text+SIC")


if __name__ == "__main__":
    main()
