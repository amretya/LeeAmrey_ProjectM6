# 📘 Student Alcohol Consumption Prediction (SDG 3: Good Health & Well-Being)

## 🔎 Overview
This project uses **machine learning** to predict whether a student has **high weekend alcohol consumption** (defined as `Walc ≥ 4`).  
The dataset comes from the UCI “Student Alcohol Consumption” study (`student-mat.csv`, `student-por.csv`).  

Our model helps explore **youth health risks** (linked to SDG 3) by analyzing demographic, social, and academic factors.  

---

## 📂 Project Structure
```
.
├── data/
│   ├── raw/              # Original student-mat.csv, student-por.csv
│   └── processed/        # Auto-generated merged dataset
├── models/               # Trained model, preprocessor, tuned threshold
├── outputs/
│   ├── metrics/          # Evaluation reports in JSON
│   └── predictions/      # Batch prediction results
├── src/
│   └── run.py            # Main CLI pipeline
├── docs/                 # Project summary, requirements, ethics, test plan
└── README.md             # This file
```

---

## ⚙️ Installation
1. Clone the repository and enter the project directory.  
2. Install Python ≥ 3.9 and dependencies:  
   ```bash
   pip install -r requirements.txt
   ```
3. Place the raw datasets into `data/raw/`:  
   - `student-mat.csv`  
   - `student-por.csv`  

---

## 🚀 Usage (CLI Pipeline)
All commands are run from the **project root**:

### 1. Prepare dataset
```bash
python -m src.run prepare
```
- Merges raw CSVs  
- Creates binary label `HighWalc`  
- Saves to `data/processed/students_merged.csv`

---

### 2. Train model
```bash
python -m src.run train
```
- Trains **Calibrated Logistic Regression**  
- Optionally compares with **Calibrated RandomForest**  
- Tunes F1-optimal threshold  
- Saves artifacts to `models/` and metrics to `outputs/metrics/`

Skip RandomForest:
```bash
python -m src.run train --no-rf
```

---

### 3. Batch prediction
```bash
python -m src.run predict   --input data/processed/students_merged.csv   --output outputs/predictions/batch_predictions.csv
```
- Applies preprocessing + trained model  
- Uses tuned threshold from `models/threshold.json`  
- Adds `prob_HighWalc` and `pred_HighWalc` columns

---

### 4. Retrain (if model underperforms)
```bash
python -m src.run retrain --accuracy-threshold 0.99
```
- Evaluates accuracy at tuned threshold  
- Retrains if accuracy falls below the threshold  
- Demo: setting 0.99 forces retraining

---

### 5. Run all steps (end-to-end)
```bash
python -m src.run runall
```
- Prepares dataset  
- Trains model(s)  
- Predicts on dataset  
- Retrains (forced at 0.99)  

---

## 📊 Outputs
- **Predictions** → `outputs/predictions/batch_predictions.csv`  
- **Metrics** → `outputs/metrics/latest.json`  
- **Artifacts** → `models/`  
  - `preprocessor.joblib`  
  - `model.joblib`  
  - `threshold.json`  
---

## 🧾 License
Educational use only
