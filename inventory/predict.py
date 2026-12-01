from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

bundle = joblib.load(ROOT / "models" / "inventory_model.pkl")
model, features = bundle["model"], bundle["features"]

LEAD_TIME = {"Fuel": 3, "Ration": 2, "Medical": 5}   # supply days

df = pd.read_csv(DATA / "inventory.csv", parse_dates=["date"])
df = df.sort_values(["item", "location", "date"]).reset_index(drop=True)
g = df.groupby(["item", "location"])["daily_use"]

df["lag_1"] = g.shift(1)
df["lag_7"] = g.shift(7)
df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
df["roll_mean_14"] = g.transform(lambda s: s.shift(1).rolling(14).mean())
df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7).std())
df["lag1_ratio"] = df["lag_1"] / df["roll_mean_7"]
df["mean14_ratio"] = df["roll_mean_14"] / df["roll_mean_7"]
df["std_ratio"] = df["roll_std_7"] / df["roll_mean_7"]
df["stock_days"] = df["stock"] / df["roll_mean_7"]

latest = df.groupby(["item", "location"]).tail(1).reset_index(drop=True)

X = pd.get_dummies(latest, columns=["item", "location"], dtype=int)
X = X.reindex(columns=features, fill_value=0)

out = latest[["item", "location"]].copy()
out["current_stock"] = latest["stock"].round(0)
out["pred_7d_demand"] = model.predict(X).round(0)
out["days_remaining"] = (out["current_stock"] / (out["pred_7d_demand"] / 7)).round(1)
out["lead_time"] = out["item"].map(LEAD_TIME)

def risk(row):
    if row["days_remaining"] < row["lead_time"]:
        return "HIGH"
    if row["days_remaining"] < row["lead_time"] * 2:
        return "MEDIUM"
    return "LOW"

out["shortage_risk"] = out.apply(risk, axis=1)
print(out.to_string(index=False))


out.to_csv(DATA / "shortage_alerts.csv", index=False)