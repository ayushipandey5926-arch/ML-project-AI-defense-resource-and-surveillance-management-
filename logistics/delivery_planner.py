from pathlib import Path
import networkx as nx
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

DEPOT = "Depot"
TARGET_DAYS = 15
KG_PER_UNIT = {"Fuel": 0.85, "Ration": 1.0, "Medical": 0.5}
RISK_ORDER = {"HIGH": 0, "MEDIUM": 1}

# Band (blocked) roads: jaise [("Depot", "Checkpoint_1")]
BLOCKED = []

# ---------- Graph ----------
roads = pd.read_csv(DATA / "roads.csv")

G = nx.Graph()
for r in roads.itertuples():
    G.add_edge(r._1, r.to, weight=r.distance_km)      # r._1 = 'from' column

for a, b in BLOCKED:
    if G.has_edge(a, b):
        G.remove_edge(a, b)

def dist(a, b):
    try:
        return nx.dijkstra_path_length(G, a, b, weight="weight")
    except nx.NetworkXNoPath:
        return float("inf")

# ---------- Demand ----------
alerts = pd.read_csv(DATA / "shortage_alerts.csv")
alerts = alerts[alerts["shortage_risk"].isin(RISK_ORDER)].copy()

need_units = alerts["pred_7d_demand"] / 7 * TARGET_DAYS - alerts["current_stock"]
alerts["send_units"] = need_units.clip(lower=0).round(0)
alerts["load_kg"] = alerts["send_units"] * alerts["item"].map(KG_PER_UNIT)
alerts["priority"] = alerts["shortage_risk"].map(RISK_ORDER)

# items of destination altogether
dest = (alerts.groupby("location")
        .agg(load_kg=("load_kg", "sum"),
             priority=("priority", "min"),
             days_remaining=("days_remaining", "min"),
             items=("item", lambda s: ", ".join(s)))
        .reset_index()
        .sort_values(["priority", "days_remaining"]))

# ---------- Vehicles ----------
vehicles = pd.read_csv(DATA / "vehicles.csv")
vehicles = vehicles.sort_values("capacity_kg", ascending=False).to_dict("records")

# ---------- Assign + routes ----------
def nearest_neighbour_route(stops):
    """Depot se shuru, har baar sabse paas wala stop."""
    route, pos, left = [DEPOT], DEPOT, list(stops)
    while left:
        nxt = min(left, key=lambda s: dist(pos, s))
        route.append(nxt); left.remove(nxt); pos = nxt
    return route

def route_distance(route):
    return sum(dist(a, b) for a, b in zip(route, route[1:]))

for v in vehicles:
    v["left"], v["stops"], v["load"] = v["capacity_kg"], [], 0.0

unassigned = []
for d in dest.itertuples():
    placed = False
    for v in vehicles:
        if d.load_kg <= v["left"]:
            v["stops"].append(d.location)
            v["left"] -= d.load_kg
            v["load"] += d.load_kg
            placed = True
            break
    if not placed:
        unassigned.append(d.location)

# ---------- Print plan ----------
plan_rows = []

print("=" * 50)
print("DELIVERY PLAN")
print("=" * 50)
for v in vehicles:
    if not v["stops"]:
        continue
    route = nearest_neighbour_route(v["stops"])
    km = route_distance(route)

    if km == float("inf"):
        print(f"\nVehicle: {v['vehicle_id']} -> ROUTE BLOCKED, delivery possible nahi: {v['stops']}")
        continue
    print(f"\nVehicle: {v['vehicle_id']}  (capacity {v['capacity_kg']} kg)")
    print(f"Load: {v['load']:.0f} kg")
    print("Route: " + " → ".join(route))
    print(f"Distance: {km:.0f} km")
    print(f"Estimated time: {km / v['speed_kmph']:.1f} hr")
    plan_rows.append({
        "vehicle_id": v["vehicle_id"],
        "load_kg": round(v["load"]),
        "stops": ", ".join(v["stops"]),
        "route": " > ".join(route),
        "distance_km": round(km),
        "time_hr": round(km / v["speed_kmph"], 1),
    })

pd.DataFrame(plan_rows, columns=["vehicle_id", "load_kg", "stops", "route", "distance_km", "time_hr"]
             ).to_csv(DATA / "delivery_plan.csv", index=False)

if unassigned:
    print("\nUNASSIGNED (capacity kam padi):", unassigned)