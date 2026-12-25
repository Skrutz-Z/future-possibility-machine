"""Generate the SYNTHETIC example dataset for a fictional outdoor-events company.

Run: python examples/generate_example_data.py
The numbers are made up, with realistic structure: growth, a strong summer season,
and revenue that drops in rainy months.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
months = pd.period_range("2021-01", "2025-12", freq="M")
season = {1: 0.45, 2: 0.5, 3: 0.7, 4: 0.9, 5: 1.25, 6: 1.7, 7: 1.85, 8: 1.75, 9: 1.3,
          10: 0.95, 11: 0.6, 12: 0.55}
rain_mean = {1: 9, 2: 8, 3: 9, 4: 10, 5: 9, 6: 8, 7: 7, 8: 7, 9: 8, 10: 9, 11: 10, 12: 10}
rows, cash = [], 250_000.0
for i, p in enumerate(months):
    m = p.month
    rainy = int(rng.poisson(rain_mean[m] * (1.5 if rng.random() < 0.15 else 1.0)))
    trend = 180_000 * 1.08 ** (i / 12)
    rain_effect = 1 - 0.022 * (rainy - rain_mean[m])
    revenue = trend * season[m] * rain_effect * rng.normal(1, 0.06)
    bookings = int(revenue / 2_400 * rng.normal(1, 0.04))
    costs = 95_000 + 0.45 * revenue * rng.normal(1, 0.03)
    cash += revenue - costs
    rows.append({"month": str(p), "revenue": round(revenue), "costs": round(costs),
                 "bookings": bookings, "rainy_days": rainy, "cash_balance": round(cash)})

out = Path(__file__).parent / "outdoor_events_monthly.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"wrote {out} ({len(rows)} rows)")
