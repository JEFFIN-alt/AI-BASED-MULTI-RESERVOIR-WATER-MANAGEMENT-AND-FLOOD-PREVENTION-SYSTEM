"""Recompute descriptive checks on existing CSVs. Standard library, read only."""
import csv
from datetime import date, timedelta
from pathlib import Path
from statistics import pvariance

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def r2(y, pred):
    return 1 - sum((a-b)**2 for a, b in zip(y, pred, strict=True)) / (len(y)*pvariance(y))


def main():
    horizons = (1, 3, 7)
    splits = [rows(f"data/processed/splits/{name}.csv") for name in ("train", "validation", "test")]
    for left, right in zip(splits, splits[1:]):
        start = min(date.fromisoformat(r["date"]) for r in right)
        counts = [sum(date.fromisoformat(r["date"])+timedelta(days=h) >= start
                      for r in left) for h in horizons]
        print("Labels reaching or crossing", start, "at +1/+3/+7:", counts)

    test = {(r["date"], r["reservoir"]): r for r in splits[-1]}
    forecasts = rows("results/lstm_pytorch_v3_logtarget/test_predictions_original_units.csv")
    print("R2 (V3, persistence) per horizon using last input inflow as persistence")
    for n in (None, "Anayirankal", "Ponmudi", "Idamalayar", "Idukki"):
        data = [r for r in forecasts if n is None or r["reservoir"] == n]
        persist = [float(test[r["date"], r["reservoir"]]["inflow_day_7"]) for r in data]
        pairs = []
        for h in horizons:
            field = f"target_{h}d_"
            y = [float(r[field+"actual"]) for r in data]
            pred = [float(r[field+"prediction"]) for r in data]
            pairs.append((round(r2(y, pred), 3), round(r2(y, persist), 3)))
        print(n or "Pooled", len(data), pairs)

    folder = "results/phase15_stage3_reproduction/phase15_3_reproduction"
    days = [date.fromisoformat(row["date"]) for row in rows(folder+"/daily_simulation_mpc.csv")]
    gaps = [(a.isoformat(), b.isoformat()) for a, b in zip(days, days[1:]) if (b-a).days != 1]
    print(len(days), "steps,", len(gaps), "non-daily transitions:", gaps)


if __name__ == "__main__":
    main()
