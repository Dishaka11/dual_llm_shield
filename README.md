# Dual-LLM Shield

Multi-layered proxy firewall for securing AI agents against indirect prompt injection (IPI), semantic drift, and excessive agency.

## Architecture

```text
Browser -> Next.js (/api/chat) -> FastAPI Gateway -> Layer 1..4 -> Groq LLM
                                      |
                                      +-> ML Service (DeBERTa ONNX)
                                      +-> SQLite audit DB + encrypted JSON logs
```

## Services

| Service | Port | Purpose |
|---------|------|---------|
| frontend | 3000 | Security console UI |
| backend | 8000 | 4-layer FastAPI gateway |
| ml-service | 8001 | DeBERTa ONNX threat monitor |

## Quick Start

### 1. Environment

Create `backend/.env`:

```env
GROQ_API_KEY=your_groq_key
ML_SERVICE_URL=http://127.0.0.1:8001/scan
DATABASE_URL=sqlite:///./dev_shield.db
AUDIT_ENCRYPTION_KEY=generate_with_python_-c_import_fernet
SHIELD_API_KEY=your_gateway_api_key
```

Create `frontend/.env.local`:

```env
BACKEND_URL=http://127.0.0.1:8000
SHIELD_API_KEY=your_gateway_api_key
```

When `SHIELD_API_KEY` is set on the backend, all gateway routes except `/api/health` require either:

- `X-Shield-Api-Key: <key>` header, or
- `Authorization: Bearer <key>`

Leave it empty during local development to disable gateway auth checks.

Generate an encryption key:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 2. Run locally

```bash
# ML service
cd ml-services
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8001

# Backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Frontend
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### 3. Docker

```bash
export GROQ_API_KEY=your_key
export AUDIT_ENCRYPTION_KEY=your_fernet_key
docker compose up --build
```

## Training & Evaluation

```bash
cd ml-services
pip install -r requirements-train.txt

# Train DeBERTa on Tensor Trust + PTP-style datasets
python -m training.train --epochs 2

# Export ONNX model used by Layer 2
python -m training.export_onnx

# Evaluate accuracy/F1 and write reports/evaluation.json
python -m training.evaluate --offline

# Benchmark Layer 2 latency
python -m training.benchmark
```

Backend firewall benchmark:

```bash
cd backend
python scripts/benchmark_firewall.py
```

Reports are written to `reports/` and exposed via:

- `GET /api/metrics/evaluation`
- `GET /api/metrics/benchmark`
- `GET /api/metrics/training`

## API Endpoints

- `POST /api/chat` — full 4-layer secure chat pipeline
- `POST /api/v1/shield/validate` — validation-only shield endpoint
- `GET /api/audit/logs` — forensic audit history
- `GET /api/audit/logs/{trace_id}` — single audit record
- `GET /api/health` — gateway health

## Tests

```bash
cd backend
pytest tests -q
```

## PDF Requirement Coverage

- FR1: Unicode normalization + regex sanitization
- FR1.2: Separated `user_intent` and `untrusted_source_data`
- FR2: DeBERTa-v3 ONNX threat monitor + sliding window
- FR3: MiniLM semantic alignment gate (S_c < 0.75 kill-switch)
- FR4: Sandbox + human approval for risky commands
- FR5: Layer timing telemetry + benchmark scripts
- FR6: Encrypted JSON audit files + SQLite forensic DB

## Team

Batch 78 — Dual-LLM Shield Mini Project (2026)
