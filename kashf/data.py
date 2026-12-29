"""Dataset download via scikit-learn's OpenML client.

Source: OpenML dataset 1597, "creditcard" — the ULB (Universite Libre de
Bruxelles) credit-card fraud dataset: 284,807 transactions made by European
cardholders over two days in September 2013, of which 492 (0.17%) are
fraud. Features V1..V28 are anonymized PCA components; Amount is the
transaction amount. The file is ~150 MB, so it is downloaded at runtime
into ``data/`` (gitignored) and cached there; it is never committed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_PATH = DATA_DIR / "creditcard.pkl"


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict]:
    """Return (frame, stats). Frame columns: V1..V28, Amount, Class (int)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "creditcard.pkl"
    if cache.exists():
        frame = pd.read_pickle(cache)
    else:
        bunch = fetch_openml(
            data_id=1597,
            as_frame=True,
            parser="pandas",
            data_home=str(data_dir / "sklearn"),
        )
        frame = bunch.frame.copy()
        frame.to_pickle(cache)

    frame = frame.copy()
    frame["Class"] = frame["Class"].astype(int)
    for column in frame.columns:
        if column != "Class":
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    stats = {
        "source": "OpenML dataset 1597 (ULB credit card fraud), "
                  "via sklearn.datasets.fetch_openml(data_id=1597)",
        "rows": int(len(frame)),
        "fraud_rows": int((frame["Class"] == 1).sum()),
        "legitimate_rows": int((frame["Class"] == 0).sum()),
        "fraud_rate": round(float(frame["Class"].mean()), 6),
        "columns": list(frame.columns),
    }
    return frame, stats
