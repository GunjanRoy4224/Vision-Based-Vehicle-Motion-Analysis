# Vision-Based Vehicle Motion Analysis — Recruiter Demo Dashboard

Lightweight, interactive Streamlit demonstration for **Vision-Based Vehicle Motion Analysis** (`AHEAD`, `HALTED`, `SHARP_LEFT`, `SHARP_RIGHT`).

## Local Setup & Run

Run from the **repository root**:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py --server.port 8502
```

Open `http://localhost:8502` in your browser.

## How It Works

- Reuses `src/optical_flow/farneback.py`, `src/features/*` (29 engineered features), `src/pipeline/run_inference.py` (`LogisticRegression` + `custom-v4-sym` weights), and `src/postprocessing/smoothing.py` (7-frame centered majority smoothing, `causal=False`).
- Fits the `StandardScaler` + `LogisticRegression` model in-memory from the committed `data/final/feature_dataset_v2.csv` using deterministic `split_v2` reconstruction (`src/analysis/design_split.py`) if `data/processed/splits/split_v2.json` is absent.
- Uploaded videos are processed in-memory/temp-file (deleted immediately after inference) with a 25 MB and 300-frame safety cap.

## Streamlit Community Cloud Deployment

- **Repository:** `GunjanRoy4224/Vision-Based-Vehicle-Motion-Analysis`
- **Branch:** `main`
- **Main file path:** `dashboard/app.py`
- **Dependencies:** `dashboard/requirements.txt`
