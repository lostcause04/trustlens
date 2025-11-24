# TrustLens Backend API

FastAPI backend for credibility analysis.

## Endpoints
- POST `/auth/register` — register (mock)
- POST `/auth/login` — login (mock). Use header: `Authorization: Bearer mock_jwt_token`
- POST `/detect/news` — returns `{submission_id,label,confidence,explanation[],timestamp}`
- POST `/detect/review` — returns same schema with labels `Genuine|Deceptive|Spam`
- POST `/detect/job` — returns same schema with labels `Real|Fraudulent|Suspicious`
- POST `/feedback`
- GET `/feedback/{submission_id}`
- GET `/submissions`

## Run locally (Windows PowerShell)
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
Open Swagger UI at `http://localhost:8000/docs`.

## Tests
Tests mock the model to avoid downloads.
```powershell
cd backend
.venv\Scripts\Activate.ps1
python -m pytest -q
```

