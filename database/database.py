import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_PATH = DATA / "defense.db"

# table name -> CSV file (output of every module)
SOURCES = {
    "inventory": "shortage_alerts.csv",          # inventory/predict.py
    "vehicles": "vehicles.csv",                  # logistics/create_logistics_data.py
    "roads": "roads.csv",                        # logistics/create_logistics_data.py
    "deliveries": "delivery_plan.csv",           # logistics/delivery_planner.py
    "surveillance_events": "surveillance_events.csv",   # surveillance/demo_anomaly.py
}


def _read_csv(name):
    path = DATA / name
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def build_alerts(inventory, events):
    """alerts of surveillance and inventory in one table."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    if not inventory.empty:
        for r in inventory[inventory["shortage_risk"] == "HIGH"].itertuples():
            rows.append((now, "Inventory", "HIGH",
                         f"{r.item} shortage predicted at {r.location}: "
                         f"{r.days_remaining} days left (lead time {r.lead_time})"))
    if not events.empty:
        for r in events.itertuples():
            severity = "HIGH" if r.type == "ZONE_INTRUSION" else "MEDIUM"
            rows.append((r.timestamp, "Surveillance", severity, f"{r.type}: {r.detail}"))
    alerts = pd.DataFrame(rows, columns=["timestamp", "source", "severity", "message"])
    return alerts.sort_values("timestamp", ascending=False).reset_index(drop=True)


def load_all():
    """write all CSV files into sqlite database (data/defense.db)."""
    DATA.mkdir(exist_ok=True)
    tables = {name: _read_csv(csv) for name, csv in SOURCES.items()}
    tables["alerts"] = build_alerts(tables["inventory"], tables["surveillance_events"])
    with closing(sqlite3.connect(DB_PATH)) as con:
        for name, df in tables.items():
            if df.empty and len(df.columns) == 0:
                con.execute(f"DROP TABLE IF EXISTS {name}")
            else:
                df.to_sql(name, con, if_exists="replace", index=False)
        con.commit()
    return {name: len(df) for name, df in tables.items()}


def query(table):
    """read table as dataframe. empty dataframe if not exists."""
    try:
        with closing(sqlite3.connect(DB_PATH)) as con:
            return pd.read_sql(f"SELECT * FROM {table}", con)
    except Exception:
        return pd.DataFrame()


if __name__ == "__main__":
    print("Rows loaded:", load_all())