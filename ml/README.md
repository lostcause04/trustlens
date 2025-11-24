# ML pipeline

Scaffolding for training, evaluation, and explainability.

Suggested files:
- `preprocess.py` — tokenize/clean/split datasets, save to `data/processed/` and TF‑IDF to `ml/artifacts/baselines/`
- `train_baselines.py` — classic ML (LogReg/SVM/RF)
- `fine_tune_transformer.py` — fine-tune BERT/RoBERTa
- `evaluate.py` — accuracy, precision, recall, F1, confusion matrices
- `explain.py` — LIME/SHAP explanations and plots
- `configs/` — run configs; `artifacts/` — saved models/metrics

Backend currently uses a zero-shot baseline (`backend/model_service.py`).
Export your best model here and update the model service to load it.

## Quickstart (Windows PowerShell)

1) Preprocess your CSVs in `datasets/` (expects columns like `text` and `label`):
```powershell
python ml/preprocess.py --input_glob "datasets/*.csv"
```
Outputs:
- Splits: `data/processed/{train,val,test}.csv`
- Vectorizer: `ml/artifacts/baselines/tfidf.joblib`

2) Train baselines and save best model:
```powershell
python ml/train_baselines.py
```
Saves:
- `ml/artifacts/baselines/model.joblib`
- `ml/artifacts/baselines/label_encoder.joblib`
- `ml/artifacts/baselines/metrics.json`

3) Evaluate saved model on test set:
```powershell
python ml/evaluate.py
```
Writes `ml/artifacts/baselines/test_report.json`.

The backend will automatically use the saved classic model if found; otherwise it falls back to zero‑shot.

