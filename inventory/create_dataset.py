from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

np.random.seed(42)

n_days = 365
items = {"Fuel": 100, "Ration": 50, "Medical": 20}  # item: base_use
location = {"Base_A": 1.0, "Base_B": 0.7, "Base_C": 0.4}

dates = pd.date_range(start="2026-01-01", periods=n_days)

frames = []

for name, item_base in items.items():
    for loc, factor in location.items():
        sub_df = pd.DataFrame()
        sub_df["date"] = dates
        sub_df["item"] = name
        sub_df["location"] = loc
        sub_df["day_of_week"] = dates.dayofweek
        sub_df["is_weekend"] = (sub_df["day_of_week"] >= 5).astype(int)
        sub_df["loc_base_use"] = item_base * factor
        sub_df["day_number"] = range(n_days)
        frames.append(sub_df)

df = pd.concat(frames, ignore_index=True)

df["trend"] = df["loc_base_use"] * 0.0004 * df["day_number"]  # ~15% growth over the year
df["weekly_effect"] = df["is_weekend"] * 0.2 * df["loc_base_use"]
df["noise"] = df["loc_base_use"] * np.random.normal(loc=0, scale=0.05, size=len(df)) #type: ignore

df["daily_use"] = (df["loc_base_use"] + df["trend"] + df["weekly_effect"] + df["noise"]).clip(lower=0)

LEAD_TIME = {"Fuel": 3, "Ration": 2, "Medical": 5}

df["stock"] = 0.0
df["restock"] = 0.0

for (item, loc), grp in df.groupby(["item", "location"], sort=False):
    base = grp["loc_base_use"].iloc[0]
    use = grp["daily_use"].to_numpy()
    lead = LEAD_TIME[item]

    stock = base * 15          # stock of starting 15 days
    pending = {}               # day : how much stock will arrive
    stock_list, restock_list = [], []

    for d in range(len(use)):
        arrived = pending.pop(d, 0.0)             # today stock arrived
        stock += arrived
        stock = max(stock - use[d], 0.0)          # today use
        if not pending and stock < base * 10:     # if stock < 10 days of use -> order
            delay = lead + np.random.randint(0, 5)
            pending[d + delay] = base * 25
        stock_list.append(stock)
        restock_list.append(arrived)

    df.loc[grp.index, "stock"] = stock_list
    df.loc[grp.index, "restock"] = restock_list
    
# Round numeric columns to 2 decimals without warning on datetime
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].round(2)

DATA.mkdir(parents=True, exist_ok=True)
df.to_csv(DATA / "inventory.csv", index=False)

print("Dataset shape:", df.shape)
print("\nStock Summary:")
print(df.groupby(["item", "location"])["stock"].agg(["min", "mean", "max"]))
print("\nZero-stock days:", (df["stock"] == 0).sum())
