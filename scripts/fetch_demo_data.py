from __future__ import annotations

from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    frame = pd.read_csv(URL)
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(frame)} rows, {frame.shape[1]} columns)")


if __name__ == "__main__":
    main()
