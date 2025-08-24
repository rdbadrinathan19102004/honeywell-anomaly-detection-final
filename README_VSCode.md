# Multivariate Time Series Anomaly Detection (VS Code How-To)

## 1) Prereqs
- Install **Python 3.9–3.12** from python.org
- Install **VS Code**
- VS Code extensions: *Python* (Microsoft)

## 2) Create your project folder
```
AnomalyProject/
  anomaly_multivar.py
  requirements.txt
  your_data.csv  # put your CSV here
```

## 3) Create a virtual environment (recommended)
Open a terminal in VS Code (``Ctrl+` ``) and run:
```bash
python -m venv .venv
# Activate it:
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

# Install deps
pip install -r requirements.txt
```

## 4) Run from VS Code Terminal
Basic:
```bash
python anomaly_multivar.py --input your_data.csv --output your_data_scored.csv
```

With explicit normal window (TEP example):
```bash
python anomaly_multivar.py \
  --input TEP_Train_Test.csv \
  --output TEP_Train_Test_scored.csv \
  --normal-start "2004-01-01 00:00:00" \
  --normal-end   "2004-01-05 23:59:59"
```

Common options:
- `--timestamp-col` to force the timestamp column name
- `--label-col` if you already have a normal flag column
- `--variance-keep 0.995` to retain more PCA variance
- `--top-k 7` number of top contributors
- `--min-contrib 0.01` minimum share (1%) to include a contributor

## 5) Add a VS Code Run/Debug config (optional)
Create `.vscode/launch.json` with:
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Run anomaly script",
      "type": "python",
      "request": "launch",
      "program": "${workspaceFolder}/anomaly_multivar.py",
      "console": "integratedTerminal",
      "args": [
        "--input", "${workspaceFolder}/your_data.csv",
        "--output", "${workspaceFolder}/your_data_scored.csv",
        "--normal-start", "2004-01-01 00:00:00",
        "--normal-end",   "2004-01-05 23:59:59"
      ]
    }
  ]
}
```

## 6) Output
The script writes a new CSV with **8 additional columns**:
- `Abnormality_score` (0..100 percentile, higher = more anomalous)
- `top_feature_1` … `top_feature_7` (per-row contributors ranked by residual share)
Empty strings appear if <7 features meaningfully contribute.

## 7) Notes & Tips
- If **no timestamp** is found and you don’t pass one, the **first 72+ rows** are used for training.
- Constant-variance columns are dropped automatically.
- Missing values/inf are forward-filled, back-filled, and linearly interpolated.
- For long datasets, prefer 0.99 variance (fast) and try 0.995–0.999 for more sensitivity.
