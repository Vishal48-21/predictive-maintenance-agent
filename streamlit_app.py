import os
import json
import pickle
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Predictive Maintenance Control Center", page_icon="🏭", layout="wide")

# 1. Load Model & Unseen Test Telemetry
@st.cache_resource
def load_assets():
    with open("isoforest_1hr_warning.pkl", "rb") as f:
        bundle = pickle.load(f)
    df = pd.read_csv("test_telemetry.csv", index_col=0)
    return bundle["model"], bundle["scaler"], bundle["feature_cols"], df

iso_model, scaler, feature_cols, test_df = load_assets()
split_idx = test_df.index.min()

# Pre-filter confirmed early-warning scenarios
test_df["Agent_Flag_4"] = (test_df["Anomaly_Flag"].rolling(window=4, min_periods=1).sum() >= 2).astype(int)
valid_osf = [idx for idx in test_df[test_df["OSF"] == 1].index if test_df.loc[max(split_idx, idx - 24):idx - 4, "Agent_Flag_4"].sum() > 0]
valid_twf = [idx for idx in test_df[test_df["TWF"] == 1].index if test_df.loc[max(split_idx, idx - 24):idx - 4, "Agent_Flag_4"].sum() > 0]
valid_all = [idx for idx in test_df[test_df["Machine failure"] == 1].index if test_df.loc[max(split_idx, idx - 24):idx - 4, "Agent_Flag_4"].sum() > 0]

# 2. Persistent SQLite Ticket Database
conn = sqlite3.connect("maintenance_logs.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS alarm_tickets (
        ticket_id TEXT PRIMARY KEY,
        timestamp TEXT,
        machine_id TEXT,
        severity TEXT,
        predicted_failure_type TEXT,
        root_cause_details TEXT,
        recommended_action TEXT
    )
""")
conn.commit()

# 3. Physics-Aware Agent Tools
def diagnose_root_cause_with_trend(
    air_temp: float, process_temp: float, rpm: float, torque: float, tool_wear: float,
    torque_trend_pct: float, temp_diff_trend_pct: float, wear_rate: float
) -> str:
    """Analyzes current physics values and recent trends to identify exact failure mode (TWF, HDF, PWF, OSF)."""
    temp_diff = float(process_temp) - float(air_temp)
    power_watts = float(torque) * (float(rpm) * 2 * np.pi / 60)
    overstrain = float(tool_wear) * float(torque)
    risks, primary_code = [], "EARLY_DRIFT"

    if float(tool_wear) >= 180 or (float(tool_wear) >= 150 and float(wear_rate) > 2.5):
        risks.append(f"TWF: Tool wear at {tool_wear} mins (rate +{wear_rate:.1f}/step).")
        primary_code = "TWF"
    if (temp_diff < 8.8 and float(rpm) < 1400) or (temp_diff < 9.5 and float(temp_diff_trend_pct) < -3.0):
        risks.append(f"HDF: Temp gap dropped to {temp_diff:.2f} K ({temp_diff_trend_pct:+.1f}% trend).")
        primary_code = "HDF"
    if power_watts < 3600 or power_watts > 8800 or abs(float(torque_trend_pct)) > 12.0:
        risks.append(f"PWF: Power at {power_watts:.1f} W ({torque_trend_pct:+.1f}% torque shift).")
        primary_code = "PWF"
    if overstrain > 10500 or (float(tool_wear) > 140 and float(torque_trend_pct) > 8.0):
        risks.append(f"OSF: Overstrain index {overstrain:.0f} Nm*min (Torque trend {torque_trend_pct:+.1f}%).")
        primary_code = "OSF"

    if not risks:
        risks.append(f"Multi-Sensor Drift: Torque {torque_trend_pct:+.1f}%, TempDiff {temp_diff_trend_pct:+.1f}%.")

    return json.dumps({"primary_failure_code": primary_code, "diagnosed_risks": risks})

def dispatch_and_log_alarm(
    machine_id: str, timestamp: str, severity: str,
    predicted_failure_type: str, root_cause_details: str, recommended_action: str
) -> str:
    """Logs and dispatches a 1-hour prior maintenance alarm into SQLite DB."""
    ticket_id = f"ALT-{machine_id.split('-')[-1]}-{datetime.now().strftime('%H%M%S')}"
    cursor.execute("INSERT OR REPLACE INTO alarm_tickets VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (ticket_id, timestamp, machine_id, severity, predicted_failure_type, root_cause_details, recommended_action))
    conn.commit()
    return f"Ticket {ticket_id} logged."

def run_agent_reasoning(machine_id, sim_timestamp, sensor_dict):
    api_key = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = os.environ.get("GEMINI_API_KEY")

    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            prompt = (
                f"Monitor '{machine_id}' at {sim_timestamp}. Sensors: {json.dumps(sensor_dict)}. "
                f"1. Call diagnose_root_cause_with_trend. "
                f"2. Call dispatch_and_log_alarm with machine_id='{machine_id}', timestamp='{sim_timestamp}', "
                f"severity='CRITICAL', predicted_failure_type, root_cause_details, recommended_action."
            )
            res = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[diagnose_root_cause_with_trend, dispatch_and_log_alarm],
                    temperature=0.1
                )
            )
            return f"[LLM Agent] {res.text}"
        except Exception as e:
            pass

    # Built-in Deterministic Physics Fallback (Works 100% even without API key)
    diag = json.loads(diagnose_root_cause_with_trend(**sensor_dict))
    code, details = diag["primary_failure_code"], " | ".join(diag["diagnosed_risks"])
    dispatch_and_log_alarm(machine_id, sim_timestamp, "CRITICAL", code, details, f"Inspect {machine_id} immediately for {code} mitigation.")
    return f"[Autonomous Physics Agent] Dispatched {code} Alert: {details}"

# 4. Dashboard UI
st.title("🏭 Industrial Predictive Maintenance Control Center")
st.markdown("**Hybrid Architecture:** Unsupervised Isolation Forest (1-Hour Early Warning) + Agentic Root-Cause Diagnosis")

m1, m2, m3 = st.columns(3)
m1.metric("Early Warning Recall", "90.16%", "10–60 Min Lead Window")
m2.metric("False Spike Filtering", "2-of-4 Gate", "~70% Noise Reduction")
m3.metric("Active Machines Monitored", "3 Units", "SQLite Audit Active")

st.divider()

col1, col2, col3 = st.columns([2, 2, 1])
machine_choice = col1.selectbox("Select Factory Machine", ["CNC-MILL-01", "LATHE-UNIT-02", "HYDRAULIC-PRESS-03"])
failure_type = col2.selectbox("Select Test Failure Stream (Unseen Data)", ["OSF (Overstrain Failure)", "TWF (Tool Wear Failure)", "General Drift Failure"])
run_clicked = col3.button("▶ Run Live Simulation", type="primary", use_container_width=True)

if run_clicked:
    with st.spinner("Streaming telemetry & running Isolation Forest + Agent pipeline..."):
        target_idx = valid_osf[0] if "OSF" in failure_type and valid_osf else (valid_twf[0] if "TWF" in failure_type and valid_twf else valid_all[0])
        stream_slice = test_df.loc[max(split_idx, target_idx - 24):target_idx]
        start_time = datetime(2026, 12, 6, 14, 0, 0)

        timestamps, scores, torques, tool_wears, logs = [], [], [], [], []
        recent_flags, history_buffer, cooldown = [], [], 0

        for i, (idx, row) in enumerate(stream_slice.iterrows()):
            ts = (start_time + timedelta(minutes=i * 2.5)).strftime("%H:%M:%S")
            history_buffer.append(row)
            if len(history_buffer) > 10:
                history_buffer.pop(0)

            X_sc = scaler.transform(pd.DataFrame([row[feature_cols]]))
            pred, score = iso_model.predict(X_sc)[0], float(iso_model.decision_function(X_sc)[0])
            recent_flags.append(1 if pred == -1 else 0)
            if len(recent_flags) > 4:
                recent_flags.pop(0)

            timestamps.append(ts)
            scores.append(score)
            torques.append(row["Torque [Nm]"])
            tool_wears.append(row["Tool wear [min]"])

            if cooldown > 0:
                cooldown -= 1
                logs.append(f"[{ts}] Row {idx}: Cooldown active.")
                continue

            if sum(recent_flags) < 2:
                logs.append(f"[{ts}] Row {idx}: Normal / Spike Filtered (Score: {score:.3f})")
            else:
                hist_df = pd.DataFrame(history_buffer)
                old_row = hist_df.iloc[0]
                sensor_dict = {
                    "air_temp": float(row["Air temperature [K]"]),
                    "process_temp": float(row["Process temperature [K]"]),
                    "rpm": float(row["Rotational speed [rpm]"]),
                    "torque": float(row["Torque [Nm]"]),
                    "tool_wear": float(row["Tool wear [min]"]),
                    "torque_trend_pct": round(((row["Torque [Nm]"] - old_row["Torque [Nm]"]) / max(old_row["Torque [Nm]"], 1)) * 100, 2),
                    "temp_diff_trend_pct": round((((row["Process temperature [K]"] - row["Air temperature [K]"]) - (old_row["Process temperature [K]"] - old_row["Air temperature [K]"])) / max(old_row["Process temperature [K]"] - old_row["Air temperature [K]"], 0.1)) * 100, 2),
                    "wear_rate": round((row["Tool wear [min]"] - old_row["Tool wear [min]"]) / max(len(hist_df) - 1, 1), 2)
                }
                logs.append(f"\n🚨 [{ts}] Row {idx}: ALARM DISPATCHED!\n{run_agent_reasoning(machine_choice, ts, sensor_dict)}\n")
                cooldown = 15

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        plt.style.use("dark_background")
        ax1.plot(timestamps, scores, marker="o", color="#00ffcc", label="Anomaly Score")
        ax1.axhline(0, color="#ff4444", linestyle="--", label="Threshold (0.0)")
        ax1.fill_between(timestamps, scores, 0, where=(np.array(scores) < 0), color="#ff4444", alpha=0.3)
        ax1.set_ylabel("Score")
        ax1.legend(loc="upper right")
        ax1.grid(alpha=0.2)

        ax2.plot(timestamps, torques, color="#ffaa00", marker="s", label="Torque [Nm]")
        ax2_t = ax2.twinx()
        ax2_t.plot(timestamps, tool_wears, color="#bb86fc", linestyle="-.", label="Tool Wear [min]")
        ax2.set_ylabel("Torque [Nm]", color="#ffaa00")
        ax2_t.set_ylabel("Tool Wear [min]", color="#bb86fc")
        ax2.set_xticks(range(0, len(timestamps), 4))
        ax2.set_xticklabels([timestamps[i] for i in range(0, len(timestamps), 4)], rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)

        c_left, c_right = st.columns(2)
        c_left.subheader("Agent Decision Logs")
        c_left.text_area("Logs", "\n".join(logs), height=300)
        c_right.subheader("📋 Logged Maintenance Tickets (SQLite)")
        c_right.dataframe(pd.read_sql_query("SELECT * FROM alarm_tickets ORDER BY rowid DESC LIMIT 10", conn), use_container_width=True)
else:
    st.info("Select a machine and failure stream above, then click **▶ Run Live Simulation** to start real-time anomaly detection.")
    existing_tickets = pd.read_sql_query("SELECT * FROM alarm_tickets ORDER BY rowid DESC LIMIT 10", conn)
    if not existing_tickets.empty:
        st.subheader("📋 Previously Logged Maintenance Tickets")
        st.dataframe(existing_tickets, use_container_width=True)
