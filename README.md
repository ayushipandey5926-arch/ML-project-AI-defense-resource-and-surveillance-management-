# 🛡️ AI-Based Defense Resource & Surveillance Management System

A college-level machine learning project with three connected modules, a common SQLite database and a Streamlit dashboard.

> **Note:** all data is synthetic. This is a learning project, not an operational defence system.

## Modules

| Module | What it does | Main techniques |
|---|---|---|
| 📦 **Inventory Shortage Prediction** | Predicts the next 7 days of demand for each item (Fuel, Ration, Medical) at each base and gives a LOW / MEDIUM / HIGH shortage risk | Lag, rolling and ratio features, Ridge regression (compared with Random Forest and XGBoost) |
| 🚚 **Smart Supply Route & Delivery Planner** | Calculates loads, assigns vehicles and finds routes. Re-plans automatically when a road is blocked | NetworkX graph, Dijkstra shortest path, nearest-neighbour routing |
| 🛰️ **AI-Enhanced Surveillance & Anomaly Detection** | Brightens dark frames, detects people and vehicles, and raises zone-intrusion and crowd alerts | OpenCV (CLAHE + gamma), YOLOv8n, rule-based alerts |
| 🗄️ **Database + Dashboard** | One SQLite database and a 5-tab dashboard (Overview, Inventory, Logistics, Surveillance, Alerts) | SQLite, pandas, Streamlit |

## Results

Inventory model, test period (days 301-365), error in units of 7-day demand:

| Model | MAE | RMSE |
|---|---|---|
| Baseline (rolling mean x 7) | 5.05 | 7.08 |
| Random Forest | 6.58 | 9.07 |
| XGBoost | 7.39 | 13.69 |
| Random Forest (ratio target) | 5.05 | 7.13 |
| **Ridge (selected)** | **4.56** | **6.36** |

Tree models fail here because the demand has an upward trend and trees cannot predict above the values they saw in training. Ridge can extend the trend.

Delivery plan (normal): vehicle V01 carries 1094 kg, route Depot → Base_A → Base_B → Base_C, 220 km, 4.4 hr.
With the road Depot–Checkpoint_1 blocked: Depot → Base_B → Base_C → Base_A, 265 km, 5.3 hr.

## Project structure

```
inventory/      create_dataset.py, train_model.py, predict.py
logistics/      create_logistics_data.py, delivery_planner.py, demo_logistics.py
surveillance/   camera.py, enhancement.py, object_detection.py, anomaly_detection.py, demo_*.py
database/       database.py
dashboard/      app.py
data/           generated CSV files, database and demo images
models/         saved inventory model
```

## Setup and run

Python 3.12 is recommended (PyTorch does not support newer versions yet on some systems).

```powershell
py -3.12 -m venv venv312
.\venv312\Scripts\python.exe -m pip install numpy pandas scikit-learn matplotlib xgboost networkx joblib opencv-python ultralytics streamlit
```

Run the pipeline in this order:

```powershell
.\venv312\Scripts\python.exe inventory\create_dataset.py
.\venv312\Scripts\python.exe inventory\train_model.py
.\venv312\Scripts\python.exe inventory\predict.py
.\venv312\Scripts\python.exe logistics\create_logistics_data.py
.\venv312\Scripts\python.exe logistics\delivery_planner.py
.\venv312\Scripts\python.exe logistics\demo_logistics.py
.\venv312\Scripts\python.exe database\database.py
```

Surveillance live demo (webcam or video file; keys: `d` darkness, `r` record, `s` snapshot, `q` quit):

```powershell
.\venv312\Scripts\python.exe surveillance\demo_surveillance.py
```

Dashboard:

```powershell
.\venv312\Scripts\python.exe -m streamlit run dashboard\app.py
```

The YOLOv8n weights (`yolov8n.pt`) are downloaded automatically on first use.

## Limitations

- Synthetic data, so accuracy is better than it would be on real stock records; the gain of Ridge over the baseline is about 10%.
- Routing is greedy (nearest neighbour) and each vehicle makes one trip.
- The surveillance module uses a pre-trained detector without tracking, so it cannot detect loitering, and it was not evaluated on real surveillance footage.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, NetworkX, OpenCV, Ultralytics YOLOv8, SQLite, Streamlit, matplotlib.
