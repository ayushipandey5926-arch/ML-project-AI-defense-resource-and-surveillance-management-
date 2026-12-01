"""Logistics demo: normal route vs. route jab ek road band ho jaye.
Run: python logistics/demo_logistics.py   (image data/logistics_demo.png mein bhi save hoti hai)"""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

DEPOT = "Depot"
TARGET_DAYS = 15
KG_PER_UNIT = {"Fuel": 0.85, "Ration": 1.0, "Medical": 0.5}
RISK_ORDER = {"HIGH": 0, "MEDIUM": 1}
BLOCKED_DEMO = [("Depot", "checkpoint_A")]        


POS = {"Depot": (0, 0), "checkpoint_A": (2, 1.6), "checkpoint_B": (2, -1.6),
       "Base_A": (4.2, 2.6), "Base_B": (4.6, 0), "Base_C": (4.2, -2.6)}
SHORT = {"checkpoint_A": "CP-A", "checkpoint_B": "CP-B"}
RISK_COLOR = {"HIGH": "#d62728", "MEDIUM": "#ff9900", "LOW": "#2ca02c"}
ROUTE_COLORS = ["#1f77b4", "#9467bd", "#17becf"]


def make_graph(blocked):
    roads = pd.read_csv(DATA / "roads.csv")
    G = nx.Graph()
    for r in roads.itertuples():
        G.add_edge(r._1, r.to, weight=r.distance_km)
    for a, b in blocked:
        if G.has_edge(a, b):
            G.remove_edge(a, b)
    return G


def plan(blocked):
    """Planner jaisi hi logic: demand -> vehicles -> nearest-neighbour routes."""
    G = make_graph(blocked)
    dist = lambda a, b: (nx.dijkstra_path_length(G, a, b, weight="weight")
                         if nx.has_path(G, a, b) else float("inf"))

    alerts = pd.read_csv(DATA / "shortage_alerts.csv")
    risk_by_base = alerts.groupby("location")["shortage_risk"].agg(
        lambda s: min(s, key=lambda r: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}[r])).to_dict()

    need = alerts[alerts["shortage_risk"].isin(RISK_ORDER)].copy()
    units = (need["pred_7d_demand"] / 7 * TARGET_DAYS - need["current_stock"]).clip(lower=0).round(0)
    need["load_kg"] = units * need["item"].map(KG_PER_UNIT)
    need["priority"] = need["shortage_risk"].map(RISK_ORDER)
    dest = (need.groupby("location").agg(load_kg=("load_kg", "sum"), priority=("priority", "min"),
                                         days=("days_remaining", "min"))
            .reset_index().sort_values(["priority", "days"]))

    vehicles = pd.read_csv(DATA / "vehicles.csv").sort_values("capacity_kg", ascending=False).to_dict("records")
    for v in vehicles:
        v.update(left=v["capacity_kg"], stops=[], load=0.0)
    for d in dest.itertuples():
        for v in vehicles:
            if d.load_kg <= v["left"]:
                v["stops"].append(d.location); v["left"] -= d.load_kg; v["load"] += d.load_kg
                break

    result = []
    for v in vehicles:
        if not v["stops"]:
            continue
        route, pos, left = [DEPOT], DEPOT, list(v["stops"])
        while left:
            nxt = min(left, key=lambda s: dist(pos, s))
            route.append(nxt); left.remove(nxt); pos = nxt
        km = sum(dist(a, b) for a, b in zip(route, route[1:]))
        edges = []
        if km != float("inf"):
            for a, b in zip(route, route[1:]):
                p = nx.dijkstra_path(G, a, b, weight="weight")
                edges += list(zip(p, p[1:]))
        result.append({"vehicle": v["vehicle_id"], "load": v["load"], "route": route, "km": km,
                       "hours": km / v["speed_kmph"], "edges": edges})
    return G, result, risk_by_base


def draw_panel(ax, title, blocked):
    G, result, risk = plan(blocked)
    full = make_graph([])                              # saari roads (band wali bhi) dikhane ke liye
    open_edges = [e for e in full.edges if tuple(sorted(e)) not in {tuple(sorted(b)) for b in blocked}]
    nx.draw_networkx_edges(full, POS, ax=ax, edgelist=open_edges, edge_color="#c8c8c8", width=2)
    for a, b in blocked:
        nx.draw_networkx_edges(full, POS, ax=ax, edgelist=[(a, b)], edge_color="#d62728",
                               width=3, style="dashed")
        (x1, y1), (x2, y2) = POS[a], POS[b]
        ax.text((x1 + x2) / 2 - 0.25, (y1 + y2) / 2 + 0.35, "BLOCKED", color="#d62728",
                ha="center", fontsize=10, fontweight="bold")
    for i, r in enumerate(result):
        used = {tuple(sorted(e)) for e in r["edges"]}
        nx.draw_networkx_edges(full, POS, ax=ax, edgelist=[e for e in full.edges if tuple(sorted(e)) in used],
                               edge_color=ROUTE_COLORS[i % 3], width=5, alpha=0.85)
    nx.draw_networkx_edge_labels(full, POS, ax=ax, font_size=8,
                                 edge_labels={(u, v): f"{d['weight']} km" for u, v, d in full.edges(data=True)},
                                 bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    colors = []
    for n in full.nodes:
        colors.append("#333333" if n == DEPOT else "#9a9a9a" if n.lower().startswith("check") else RISK_COLOR[risk[n]])
    nx.draw_networkx_nodes(full, POS, ax=ax, node_color=colors, node_size=1500)
    nx.draw_networkx_labels(full, POS, ax=ax, labels={n: SHORT.get(n, n) for n in full.nodes},
                            font_size=9, font_color="white", font_weight="bold")
    lines = []
    for r in result:
        if r["km"] == float("inf"):
            lines.append(f"{r['vehicle']}: NO ROUTE")
            continue
        for k, stop in enumerate(r["route"][1:], 1):
            x, y = POS[stop]
            ax.text(x + 0.38, y + 0.38, str(k), fontsize=11, fontweight="bold", color="white",
                    ha="center", va="center", bbox=dict(boxstyle="circle", fc="#1f77b4", ec="none"))
        lines.append(f"{r['vehicle']}  |  {r['load']:.0f} kg  |  {r['km']:.0f} km  |  {r['hours']:.1f} hr\n"
                     + " → ".join(r["route"]))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.text(0.5, -0.04, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=10)
    ax.set_xlim(-0.8, 5.6); ax.set_ylim(-3.4, 3.4); ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
draw_panel(axes[0], "Normal conditions", [])
draw_panel(axes[1], "Road Depot–checkpoint_A BLOCKED → automatic re-route", BLOCKED_DEMO)
fig.suptitle("Smart Supply Route Planner  (base colour = shortage risk: red HIGH, orange MEDIUM, green LOW)",
             fontsize=12)
fig.subplots_adjust(bottom=0.16, top=0.88, wspace=0.05)
out = DATA / "logistics_demo.png"
fig.savefig(out, dpi=140)
print("Saved:", out)
plt.show()