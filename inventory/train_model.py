from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge            # NEW
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

DATA = Path(__file__).resolve().parent.parent / "data"

df = pd.read_csv(DATA / "inventory.csv", parse_dates=["date"])
df = df.sort_values(["item", "location", "date"]).reset_index(drop=True)
g = df.groupby(["item", "location"])["daily_use"]

# Features (past data)
df["lag_1"] = g.shift(1)
df["lag_7"] = g.shift(7)
df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
df["roll_mean_14"] = g.transform(lambda s: s.shift(1).rolling(14).mean())
df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7).std())

# Target: next 7 days total use
df["demand_next_7d"] = g.transform(lambda s: s.rolling(7).sum().shift(-7))

df = df.dropna().reset_index(drop=True)

# NEW: ratio features (after dropna, before get_dummies)
df["lag1_ratio"] = df["lag_1"] / df["roll_mean_7"]
df["mean14_ratio"] = df["roll_mean_14"] / df["roll_mean_7"]
df["std_ratio"] = df["roll_std_7"] / df["roll_mean_7"]
df["stock_days"] = df["stock"] / df["roll_mean_7"]

df = pd.get_dummies(df, columns=["item", "location"], dtype=int)

features = ["stock", "lag_1", "lag_7", "roll_mean_7", "roll_mean_14",
            "roll_std_7", "day_of_week", "is_weekend",
            "lag1_ratio", "mean14_ratio", "std_ratio", "stock_days"] + \
           [c for c in df.columns if c.startswith(("item_", "location_"))]   # NEW: 4 ratio columns added

# Time-based split
cutoff = df["date"].min() + pd.Timedelta(days=300)
train, test = df[df["date"] < cutoff], df[df["date"] >= cutoff]
X_train, y_train = train[features], train["demand_next_7d"]
X_test, y_test = test[features], test["demand_next_7d"]

def report(name, pred):
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{name:15s} MAE={mae:8.2f}  RMSE={rmse:8.2f}")

# ---------------- MODELS SECTION ----------------
report("Baseline", test["roll_mean_7"] * 7)

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
report("RandomForest", rf.predict(X_test))

xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
xgb.fit(X_train, y_train)
report("XGBoost", xgb.predict(X_test))

# NEW: ratio target models
b_train = train["roll_mean_7"] * 7
b_test = test["roll_mean_7"] * 7

rf_r = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf_r.fit(X_train, y_train / b_train)
report("RF (ratio)", rf_r.predict(X_test) * b_test)

lr = Ridge(alpha=1.0).fit(X_train, y_train)
report("Ridge", lr.predict(X_test))
# ------------------------------------------------

# Actual vs Predicted plot
mask = (test["item_Fuel"] == 1) & (test["location_Base_A"] == 1)
plt.plot(test.loc[mask, "date"], y_test[mask], label="Actual")
plt.plot(test.loc[mask, "date"], rf.predict(X_test)[mask.values], label="RF predicted")
plt.legend(); plt.title("Fuel / Base_A: next 7-day demand"); plt.show()

import joblib

final = Ridge(alpha=1.0).fit(df[features], df["demand_next_7d"])   # train model on all data
MODELS = DATA.parent / "models"
MODELS.mkdir(exist_ok=True)
joblib.dump({"model": final, "features": features}, MODELS / "inventory_model.pkl")
print("Model saved.")