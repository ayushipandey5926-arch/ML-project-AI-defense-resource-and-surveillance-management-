from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent/"data"
DATA.mkdir(exist_ok=True)

#Roads : from,to,distance in km
roads = [
    ("Depot", "checkpoint_A", 40), ("Depot", "checkpoint_B", 55),
    ("checkpoint_A", "Base_A", 35), ("checkpoint_A", "checkpoint_B", 30),
    ("checkpoint_B", "Base_B", 45), ("checkpoint_A", "Base_B", 70),
    ("checkpoint_B", "Base_C", 60), ("Base_B", "Base_C", 40),
]
pd.DataFrame(roads,columns=["from","to","distance_km"]).to_csv(DATA/ "roads.csv", index=False)

#Vehicle : id, capacity_kg, speed_kmph
vehicles = [("V01", 1200, 50), ("V02", 800, 60), ("V03", 500, 55)]
pd.DataFrame(vehicles,columns=["vehicle_id","capacity_kg","speed_kmph"]).to_csv(DATA/ "vehicles.csv", index=False)

print("roads.csv and vehicles.csv created")