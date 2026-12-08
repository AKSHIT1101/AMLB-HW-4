# HW4: Who Should Be in the Room

Builds one 16-d embedding space for 197 stocks and 200 investors (`stocks.csv`, `managers.csv`).

## Reproduce the tables (offline)
Put the course `data/` folder next to `make_vectors.py`, then:

    pip install numpy pandas pyarrow
    python make_vectors.py            # writes stocks.csv and managers.csv
    python check_tables.py stocks.csv managers.csv

Deterministic: no random numbers, fixed SVD sign convention. Only `external.parquet` is brought in from outside.

## Files
- `make_vectors.py` - the construction (see `design.md`).
- `external.parquet` - SIC codes, masked business text and model embeddings, one row per stock x EDGAR document.
- `build_external.py` - how `external.parquet` was produced (EDGAR + the approved models at pinned revisions).
- `backtest/` - the validation code behind the numbers in `design.md` (`python backtest/run_backtests.py`).
