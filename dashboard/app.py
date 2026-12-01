import sys
from pathlib import Path

import streamlit as st  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from database.database import DB_PATH, load_all, query  # type: ignore

DATA = ROOT / "data"
RISK_ICON = {"HIGH": "🔴 HIGH", "MEDIUM": "🟠 MEDIUM", "LOW": "🟢 LOW"}

st.set_page_config(page_title="Defense Management System", page_icon="🛡️", layout="wide")
st.title("🛡️ Defense Resource & Surveillance Management")

if not DB_PATH.exists():
    load_all()
if st.sidebar.button("🔄 Refresh data"):
    load_all()
    st.rerun()
st.sidebar.caption("SQLite database is built again from CSV files.")

inv = query("inventory")
dlv = query("deliveries")
ev = query("surveillance_events")
alerts = query("alerts")

tab_home, tab_inv, tab_log, tab_surv, tab_alert = st.tabs(
    ["🏠 Overview", "📦 Inventory", "🚚 Logistics", "🛰️ Surveillance", "⚠️ Alerts"])

# ---------- Overview ----------
with tab_home:
    high = int((inv["shortage_risk"] == "HIGH").sum()) if not inv.empty else 0
    medium = int((inv["shortage_risk"] == "MEDIUM").sum()) if not inv.empty else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shortage HIGH", high)
    c2.metric("Shortage MEDIUM", medium)
    c3.metric("Deliveries planned", len(dlv))
    c4.metric("Surveillance events", len(ev))
    st.subheader("Recent alerts")
    if alerts.empty:
        st.info("No alerts yet.")
    else:
        st.dataframe(alerts.head(5), hide_index=True)

# ---------- Inventory ----------
with tab_inv:
    if inv.empty:
        st.info("Inventory data not found run inventory/predict.py first")
    else:
        view = inv.copy()
        view["risk"] = view["shortage_risk"].map(RISK_ICON)
        view = view.sort_values("days_remaining")
        st.dataframe(view.drop(columns=["shortage_risk"]), hide_index=True)
        st.subheader("Days remaining vs lead time")
        view["label"] = view["item"].str.cat(view["location"], sep=" / ")
        st.bar_chart(view.set_index("label")[["days_remaining", "lead_time"]])
        st.caption("Where days_remaining is less than lead_time, there is a HIGH risk.")

# ---------- Logistics ----------
with tab_log:
    if dlv.empty:
        st.info("Delivery plan not found run logistics/delivery_planner.py first")
    else:
        st.dataframe(dlv, hide_index=True)
        st.metric("Total distance (km)", int(dlv["distance_km"].sum()))

    # Route map demo (normal route vs blocked road)
    st.subheader("Route demo: normal vs blocked road")
    logistics_img = DATA / "logistics_demo.png"
    if logistics_img.exists():
        st.image(str(logistics_img), use_container_width=True)
        st.caption("Left: normal route. Right: the road is blocked and the route is re-planned automatically.")
    else:
        st.info("Route demo image not found. Run logistics/demo_logistics.py first.")

# ---------- Surveillance ----------
with tab_surv:
    if ev.empty:
        st.info("No surveillance events found run surveillance/demo_anomaly.py first.")
    else:
        st.dataframe(ev.sort_values("timestamp", ascending=False), hide_index=True)
        st.subheader("Events by type")
        st.bar_chart(ev["type"].value_counts())

    # Surveillance demo: snapshots and recorded video
    st.subheader("Surveillance demo")
    snaps = sorted(DATA.glob("snapshot_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if snaps:
        st.caption("Snapshots from the live demo (left: input frame, right: enhanced frame with detections).")
        for p in snaps[:3]:
            st.image(str(p), use_container_width=True)
    else:
        st.info("No snapshots yet. Run surveillance/demo_surveillance.py and press 's' to save one.")

    video = DATA / "demo_output.mp4"
    if video.exists():
        st.caption("Recorded demo video")
        try:
            st.video(str(video))
        except Exception:
            st.warning("The browser could not play this video. Use the download button below.")
        st.download_button("⬇️ Download demo video", video.read_bytes(),
                           file_name="demo_output.mp4", mime="video/mp4")
    else:
        st.info("No recording yet. Run surveillance/demo_surveillance.py and press 'r' to start recording.")

# ---------- Alerts ----------
with tab_alert:
    if alerts.empty:
        st.info("No alerts found.")
    else:
        st.dataframe(alerts, hide_index=True)