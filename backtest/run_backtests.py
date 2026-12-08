"""Re-run the validation reported in design.md for the frozen configuration.
Run from the repository root (needs data/ and external.parquet):   python backtest/run_backtests.py
All historical tests filter holdings by filing_date; see design.md section 4 for what each number means."""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import numpy as np
import make_vectors as mv
from evalcore import *

P = dict(mv.PARAMS)
Sf, Sb = make_sim("final", P["w_sic"], P["w_same"]), make_sim("backtest", P["w_sic"], P["w_same"])
l = lso_core(P, Sf)
print(f"Leave-stock-out (not time-ordered)  IPO T1={l['ipo_t1']:.3f} T2={l['ipo_t2']:.3f} | established T1={l['est_t1']:.3f} T2={l['est_t2']:.3f}")
t3 = t3_core(P, Sb); print(f"Time-ordered Test 3 analogue (Q1->Q3, Q2->Q4): {np.round(t3, 4)} mean {np.mean(t3):.4f}")
print(f"Time-ordered Test 3, established + IPO candidates (Q3->Q4): {t3b_core(P, Sb):.4f}")
for (n, a, b), g in zip(time_core(P, Sb), GROUPS):
    print(f"Cold-start group decided {g[0]}: scored IPOs={n}  T1={a:.3f}  T2={b:.3f}")
