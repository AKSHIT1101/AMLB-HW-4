#!/usr/bin/env python3
"""build_external.py - collect the outside data for HW4 and write external.parquet.

RUN THIS ON YOUR OWN MACHINE (needs internet: sec.gov and huggingface.co).

    pip install -r requirements_build.txt
    python build_external.py --user-agent "Your Name your.email@example.com"

What it does
  1. For each of the 197 stocks, reads the SEC submissions index (SIC code, state, etc.).
  2. Picks filings strictly respecting the cutoffs:
       * IPO stocks (ipo_2025H2, ipo_2026): latest prospectus-type filing (424B4 / S-1 / F-1 / Form 10 ...)
         with filing_date  <  listing_date.
       * all stocks: latest annual report (10-K / 20-F) with filing_date <= 2026-03-02   (role annual_final)
       * established stocks: also the latest annual report with filing_date <= 2025-07-01 (role annual_backtest),
         so that historical backtests only see information that was public then.
  3. Downloads each document, extracts the business description (prospectus summary + business section,
     or 10-K Item 1), masks the company's own name / ticker.
  4. Embeds the text with approved models only (pinned revisions), chunked and mean-pooled.
  5. Writes external.parquet (one row per stock x document).

It is resumable (raw downloads are cached in ./edgar_cache) and stays below ~6 requests/second.
Send back: external.parquet and qa_report.txt.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL_CUTOFF = "2026-03-02"      # holdings / filings must be public by this date
BACKTEST_CUTOFF = "2025-07-01"   # simulated decision date for the 2025H2-IPO backtests

PROSPECTUS_FORMS = ["424B4", "424B1", "424B3", "S-1/A", "S-1", "F-1/A", "F-1",
                    "10-12B/A", "10-12B", "10-12G/A", "10-12G"]
PROSPECTUS_PRIORITY = {f: i for i, f in enumerate(PROSPECTUS_FORMS)}
ANNUAL_FORMS = ["10-K", "20-F"]

# Approved models, pinned revisions (from the handout). (repo, revision, passage_prefix)
MODELS = {
    "bge":    ("BAAI/bge-base-en-v1.5",                 "70e8c52057794ed37381f7da00a03097927500a7", ""),
    "mpnet":  ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
    "e5":     ("intfloat/e5-large-v2",                  "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: "),
    "gte":    ("thenlper/gte-base",                     "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668", ""),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "7dbbc90392e2f80f3d3c277d6e90027e55de9125", ""),
}


# ----------------------------------------------------------------------------- HTTP
class Http:
    def __init__(self, user_agent, cache_dir, min_interval=0.17):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.min_interval = min_interval
        self.last = 0.0
        self.n_requests = 0

    def get(self, url, binary=False, max_bytes=40_000_000):
        key = hashlib.sha1(url.encode()).hexdigest()
        path = os.path.join(self.cache_dir, key)
        if os.path.exists(path):
            with open(path, "rb") as f:
                b = f.read()
            return b if binary else b.decode("utf-8", errors="replace")
        for attempt in range(6):
            wait = self.min_interval - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.n_requests += 1
            try:
                r = self.s.get(url, timeout=60)
            except requests.RequestException as e:
                print(f"   network error ({e}); retry {attempt + 1}", file=sys.stderr)
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                if len(r.content) > max_bytes:
                    return None
                with open(path, "wb") as f:
                    f.write(r.content)
                return r.content if binary else r.content.decode("utf-8", errors="replace")
            if r.status_code in (403, 429, 500, 502, 503, 504):
                print(f"   HTTP {r.status_code} for {url}; backing off", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
                continue
            print(f"   HTTP {r.status_code} for {url}", file=sys.stderr)
            return None
        return None


# ----------------------------------------------------------------------------- SEC index
def load_filing_table(http, cik, need_back_to="2024-01-01"):
    """Return (meta dict, DataFrame of filings) for a CIK, including older index files if needed."""
    url = f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"
    txt = http.get(url)
    if txt is None:
        return None, None
    j = json.loads(txt)
    rec = j["filings"]["recent"]
    df = pd.DataFrame({k: rec[k] for k in ["accessionNumber", "filingDate", "form", "primaryDocument"]})
    for f in j["filings"].get("files", []):
        if f.get("filingTo", "9999") >= need_back_to:
            t2 = http.get("https://data.sec.gov/submissions/" + f["name"])
            if t2:
                r2 = json.loads(t2)
                df = pd.concat([df, pd.DataFrame({k: r2[k] for k in df.columns})], ignore_index=True)
    addr = j.get("addresses", {}) or {}
    meta = {
        "sic": str(j.get("sic") or ""),
        "sic_description": j.get("sicDescription") or "",
        "state_of_inc": j.get("stateOfIncorporation") or "",
        "business_state": (addr.get("business") or {}).get("stateOrCountry") or "",
        "exchanges": ",".join(j.get("exchanges") or []),
        "entity_type": j.get("entityType") or "",
        "category": j.get("category") or "",
        "sec_name_current": j.get("name") or "",
    }
    return meta, df


def pick_documents(df, status, listing_date):
    """Return list of (accession, form, filing_date, primaryDocument, roles) in preference order per role."""
    out = {}   # (role) -> list of candidate rows (sorted best-first)
    d = df.copy()
    d["filingDate"] = d["filingDate"].astype(str)
    if status != "established":
        c = d[d["form"].isin(PROSPECTUS_FORMS) & (d["filingDate"] < str(listing_date))].copy()
        c["prio"] = c["form"].map(PROSPECTUS_PRIORITY)
        c = c.sort_values(["filingDate", "prio"], ascending=[False, True])
        out["prospectus"] = c.head(5).to_dict("records")
    a = d[d["form"].isin(ANNUAL_FORMS)].sort_values("filingDate", ascending=False)
    af = a[a["filingDate"] <= FINAL_CUTOFF]
    out["annual_final"] = af.head(2).to_dict("records")
    if status == "established":
        ab = a[a["filingDate"] <= BACKTEST_CUTOFF]
        out["annual_backtest"] = ab.head(2).to_dict("records")
    return out


# ----------------------------------------------------------------------------- text extraction
BLOCK_TAGS = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "section"}


def html_to_text(raw):
    """Fast HTML -> text with line breaks at block boundaries; drops scripts, styles, inline-XBRL header."""
    if "<" not in raw[:5000]:       # plain-text filing
        return clean_text(raw)
    try:
        import lxml.html
        doc = lxml.html.fromstring(raw.encode("utf-8", errors="replace"))
        for el in doc.xpath("//script|//style|//*[name()='ix:header']"):
            el.getparent().remove(el)
        for el in doc.iter():
            if not isinstance(el.tag, str):
                continue
            tag = el.tag.lower()
            if tag in BLOCK_TAGS:
                el.tail = "\n" + (el.tail or "")
            elif tag in ("td", "th"):
                el.tail = " " + (el.tail or "")
        text = doc.text_content()
    except Exception:
        text = re.sub(r"<[^>]+>", "\n", raw)
    return clean_text(text)


def clean_text(t):
    t = t.replace("\xa0", " ").replace("\u200b", "").replace("\r", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


DASH = r"[\.\:\-\u2013\u2014]*"


def _earliest_valid(text, start_pat, end_pat, min_len, max_scan=600_000):
    starts = [(m.start(), m.end()) for m in re.finditer(start_pat, text)]
    ends = [m.start() for m in re.finditer(end_pat, text)]
    for s, s_end in starts:
        e = next((x for x in ends if x >= s_end), None)   # first end heading after this start heading
        if e is None or e - s > max_scan:
            continue
        if e - s >= min_len:        # skips table-of-contents hits (tiny segment between adjacent headings)
            return text[s:e]
    return None


def extract_sections(text, kind, form=""):
    """Return (business_text, method). kind: 'prospectus' | 'annual'."""
    parts, methods = [], []
    if kind == "annual":
        if form.startswith("20-F"):
            seg = _earliest_valid(text, rf"(?im)^\s*item\s*4\s*{DASH}\s*information\s+on\s+the\s+company",
                                  r"(?im)^\s*item\s*4a\b", 3000)
        else:
            seg = _earliest_valid(text, rf"(?im)^\s*item\s*1\s*{DASH}\s*(?:and\s*2\s*{DASH}\s*)?business\b",
                                  r"(?im)^\s*item\s*1a\b", 3000)
        if seg:
            parts.append(seg[:45_000]); methods.append("item1")
    else:
        summ = _earliest_valid(text, r"(?im)^\s*prospectus\s+summary\s*$", r"(?im)^\s*risk\s+factors\s*$", 3000)
        if not summ:
            summ = _earliest_valid(text, r"(?im)^\s*summary\s*$", r"(?im)^\s*risk\s+factors\s*$", 3000)
        if summ:
            parts.append(summ[:18_000]); methods.append("summary")
        biz = _earliest_valid(
            text, r"(?im)^\s*business\s*$",
            r"(?im)^\s*(management|executive\s+compensation|principal\s+(and\s+selling\s+)?(stock|share)holders|"
            r"certain\s+relationships.*|description\s+of\s+(capital\s+stock|share\s+capital).*)\s*$", 5000)
        if biz:
            parts.append(biz[:25_000]); methods.append("business")
    if parts:
        return "\n\n".join(parts), "+".join(methods)
    n = len(text)       # fallback: a slab from the front part of the document
    a = int(n * 0.08)
    return text[a:a + 30_000], "fallback"


def mask_names(text, company_name, ticker):
    """Replace the company's own name / ticker with a neutral token before any model sees the text."""
    core = re.sub(r"(?i)\b(inc|corp|corporation|ltd|limited|plc|holdings?|group|co|company|llc|l\.p|lp|n\.v|s\.a|ag|"
                  r"hk|the|class [a-z])\b\.?", " ", company_name)
    core = re.sub(r"[^\w& ]", " ", core)
    core = re.sub(r"\s+", " ", core).strip()
    pats = []
    if len(core) >= 3:
        pats.append(re.escape(core).replace(r"\ ", r"\s+"))
    full = re.sub(r"\s+", " ", company_name).strip()
    pats.append(re.escape(full).replace(r"\ ", r"\s+"))
    for p in sorted(set(pats), key=len, reverse=True):
        text = re.sub(p, "the Company", text, flags=re.I)
    if isinstance(ticker, str) and len(ticker) >= 2:
        text = re.sub(rf"\b{re.escape(ticker)}\b", "the Company", text)
    return text


# ----------------------------------------------------------------------------- embeddings
def chunk_words(text, size=180, max_chunks=32):
    w = text.split()
    ch = [" ".join(w[i:i + size]) for i in range(0, len(w), size)]
    return [c for c in ch if len(c.split()) >= 25][:max_chunks]


def embed_texts(texts, model_key, batch_size=16, max_chunks=32):
    import torch
    from sentence_transformers import SentenceTransformer
    repo, rev, prefix = MODELS[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {repo}@{rev[:8]} on {device}")
    model = SentenceTransformer(repo, revision=rev, device=device)
    model.max_seq_length = min(512, model.max_seq_length or 512)
    out = []
    for i, t in enumerate(texts):
        chunks = chunk_words(t, max_chunks=max_chunks) or [t[:1500]]
        v = model.encode([prefix + c for c in chunks], batch_size=batch_size, normalize_embeddings=True,
                         show_progress_bar=False)
        m = np.asarray(v).mean(axis=0)
        out.append((m / (np.linalg.norm(m) + 1e-12)).astype(np.float32))
        if (i + 1) % 20 == 0:
            print(f"   {model_key}: {i + 1}/{len(texts)} docs")
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-agent", required=True, help='e.g. "Jane Doe jane.doe@university.edu" (SEC requires it)')
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "external.parquet"))
    ap.add_argument("--cache", default=os.path.join(HERE, "edgar_cache"))
    ap.add_argument("--models", default="auto", help="comma list of: " + ",".join(MODELS) +
                    " | 'auto' = bge,mpnet (+e5 if a GPU is present) | 'none' = text only")
    ap.add_argument("--only", default="", help="comma list of stock_ids (for testing)")
    ap.add_argument("--max-chunks", type=int, default=32)
    args = ap.parse_args()

    if "@" not in args.user_agent or len(args.user_agent.split()) < 2:
        sys.exit('The SEC needs your real name and email in --user-agent, e.g. "Jane Doe jane@uni.edu"')

    # keep_default_na=False: a ticker like "NA" must stay the string "NA", not become NaN
    comp = pd.read_csv(os.path.join(args.data_dir, "companies.csv"), dtype=str, keep_default_na=False)
    if args.only:
        comp = comp[comp.stock_id.isin(args.only.split(","))]
    http = Http(args.user_agent, args.cache)

    rows, problems = [], []
    for k, c in enumerate(comp.itertuples(index=False), 1):
        print(f"[{k}/{len(comp)}] {c.stock_id} {c.ticker} ({c.status})")
        meta, tab = load_filing_table(http, c.sec_cik)
        if meta is None:
            problems.append(f"{c.stock_id} {c.ticker}: no SEC submissions index for CIK {c.sec_cik}")
            continue
        lst = c.listing_date or "2100-01-01"
        cands = pick_documents(tab, c.status, lst)
        chosen = {}     # accession -> dict
        for role, rlist in cands.items():
            kind = "prospectus" if role == "prospectus" else "annual"
            got = None
            for r in rlist:
                if r["accessionNumber"] in chosen:
                    chosen[r["accessionNumber"]]["roles"].add(role)
                    got = True
                    break
                url = (f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/"
                       f"{r['accessionNumber'].replace('-', '')}/{r['primaryDocument']}")
                raw = http.get(url)
                if not raw:
                    continue
                text = html_to_text(raw)
                biz, method = extract_sections(text, kind, r["form"])
                if method == "fallback" and r is not rlist[-1]:
                    continue                    # try an earlier candidate before accepting a fallback
                if len(biz) < 3000:
                    continue
                biz = mask_names(biz, c.company_name, c.ticker)
                chosen[r["accessionNumber"]] = dict(
                    roles={role}, form=r["form"], filing_date=r["filingDate"], accession=r["accessionNumber"],
                    url=url, text=biz, method=method, doc_chars_total=len(text))
                got = True
                break
            if not got and rlist:
                problems.append(f"{c.stock_id} {c.ticker}: no usable document for role {role}")
            if not rlist and role != "annual_backtest" and not (role == "annual_final" and c.status != "established"):
                problems.append(f"{c.stock_id} {c.ticker}: no filing found for role {role}")
        for d in chosen.values():
            if d["method"] == "fallback":
                problems.append(f"{c.stock_id} {c.ticker}: FALLBACK extraction for {d['form']} {d['filing_date']}")
            rows.append(dict(stock_id=c.stock_id, ticker=c.ticker, status=c.status, listing_date=c.listing_date,
                             roles=",".join(sorted(d["roles"])), form=d["form"], filing_date=d["filing_date"],
                             accession=d["accession"], url=d["url"], text=d["text"], method=d["method"],
                             n_chars=len(d["text"]), **meta))
        if k % 10 == 0:
            print(f"   ({http.n_requests} HTTP requests so far)")

    df = pd.DataFrame(rows)
    print(f"\n{len(df)} documents for {df.stock_id.nunique()} stocks")

    models = args.models
    if models == "auto":
        try:
            import torch
            models = "bge,mpnet,e5" if torch.cuda.is_available() else "bge,mpnet"
        except Exception:
            models = "bge,mpnet"
    if models != "none":
        for mk in [m.strip() for m in models.split(",") if m.strip()]:
            vecs = embed_texts(df["text"].tolist(), mk, max_chunks=args.max_chunks)
            df[f"emb_{mk}"] = [v.tolist() for v in vecs]

    df.to_parquet(args.out, index=False)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"Wrote {args.out} ({size_mb:.1f} MB)")

    # QA report
    with open(os.path.join(HERE, "qa_report.txt"), "w") as f:
        f.write(f"documents: {len(df)}  stocks: {df.stock_id.nunique()} / {len(comp)}\n")
        f.write("missing stocks: " + ", ".join(sorted(set(comp.stock_id) - set(df.stock_id))) + "\n")
        f.write("extraction methods:\n" + df.method.value_counts().to_string() + "\n")
        f.write("roles:\n" + df.roles.value_counts().to_string() + "\n")
        f.write("sic missing: " + ", ".join(sorted(df[df.sic == ""].stock_id.unique())) + "\n")
        f.write("short texts (<8000 chars):\n" + df[df.n_chars < 8000][["stock_id", "ticker", "form", "n_chars", "method"]].to_string() + "\n")
        f.write("\nPROBLEMS:\n" + "\n".join(problems) + "\n")
    print("Wrote qa_report.txt;", len(problems), "problems noted")
    print("Please send back external.parquet and qa_report.txt")


if __name__ == "__main__":
    main()
