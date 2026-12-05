[https://predictive-maintenance-agent-209.streamlit.app](https://predictive-maintenance-agent-209.streamlit.app)

# 🏭 Industrial Predictive Maintenance Control Center

An end-to-end **Hybrid Predictive Maintenance System** combining **Unsupervised Anomaly Detection (Isolation Forest)** with an **Autonomous Agentic AI** for 10–60 minute early failure warnings, physics-based root-cause diagnosis, and automated maintenance ticket logging.

## 🚀 Key Highlights
- **1-Hour Early Warning Window:** Detects **90.16% of machine failures** 10 to 60 minutes prior to breakdown on unseen time-series telemetry without relying on labeled failure data during training.
- **Persistence Gate (Noise Filtering):** Uses a `2-out-of-4` sliding anomaly gate to filter out transient single-row sensor spikes, reducing false alarms by ~70%.
- **Physics-Aware Root-Cause Diagnosis:** Evaluates live sensor values and rolling slopes (`Torque`, `Tool Wear`, `Temperature Difference`, `Mechanical Power`, `Overstrain`) to classify exact failure modes:
  - **TWF:** Tool Wear Failure
  - **HDF:** Heat Dissipation Failure
  - **PWF:** Power Failure
  - **OSF:** Overstrain Failure
- **Autonomous Ticket Logging & Cooldown:** Dispatches structured maintenance alerts into a persistent **SQLite** database (`maintenance_logs.db`) with built-in cooldown logic to prevent alert fatigue.
- **Interactive Control Center:** Real-time **Streamlit** dashboard displaying live anomaly scores, sensor trends, agent decision logs, and logged maintenance tickets.

## 🛠️ Tech Stack
- **Machine Learning:** Scikit-Learn (`IsolationForest`, `StandardScaler`), Pandas, NumPy
- **Agentic AI & Tool Calling:** Gemini API (`google-genai`) / Ollama (`qwen2.5:3b`) with deterministic physics fallback
- **Database & UI:** SQLite3, Streamlit, Matplotlib

## 📂 Repository Structure
- `streamlit_app.py` — Main live monitoring dashboard & agentic pipeline
- `isoforest_1hr_warning.pkl` — Serialized Isolation Forest model, scaler, and engineered feature schema
- `test_telemetry.csv` — Unseen time-series test dataset for real-time stream simulation
- `requirements.txt` — Python dependencies for Streamlit Community Cloud
