# ml-pipeline: train, track, serve and monitor a model with one template

An MLOps starter kit: plug any model into one small Python interface and get experiment tracking (MLflow), a REST API (FastAPI), metrics (Prometheus + Grafana), Docker images, Kubernetes manifests and CI/CD around it. A working Iris classifier is included as the reference model.

## Problem

Most ML projects stop at a notebook. Getting the same model into a tracked, versioned, monitored service usually means rewriting the glue (config, logging to a tracker, an API, Dockerfiles, deploy files) for every new project. That glue is where reproducibility and "which model is in production?" get lost.

## Approach

- **One interface, everything else generic.** A model only implements `ModelWrapper` (`train`, `predict`, `save`, `load`) in `src/model.py`. The trainer (`src/training/train.py`) and the API (`src/serving/main.py`) only talk to that interface, so swapping sklearn for PyTorch touches one file.
- **One config file.** `config.yaml` (written by the `python setup.py` wizard, overridable by environment variables in `src/config.py`) tells the trainer and server which model class to load and where MLflow lives.
- **Tracking by default.** Training logs params, metrics and the model artifact to MLflow (Postgres for metadata, MinIO as S3-style artifact store), so every served model can be traced back to a run.
- **Observable serving.** FastAPI exposes `/predict`, `/health`, `/model/info` and `/metrics`; Prometheus scrapes request counts and latency, Grafana is pre-provisioned.
- **Shippable.** Separate Dockerfiles for training and serving, Kustomize overlays for staging and production (HPA 2 to 10 replicas), GitHub Actions for lint, test, image build and deploy.

```mermaid
flowchart TB
    subgraph Template["Bootstrap Template"]
        CONFIG[config.yaml]
        TRAIN[train.py]
        SERVE[FastAPI Server]
        DOCKER[Dockerfiles]
        K8S[K8s Manifests]
        CICD[GitHub Actions]
    end

    subgraph YourCode["Your Model Code"]
        MODEL[model.py]
        PREPROCESS[preprocess.py]
        REQ[requirements.txt]
    end

    subgraph Infrastructure["Infrastructure - docker-compose up"]
        MLFLOW[MLflow Server]
        MINIO[MinIO Storage]
        PROM[Prometheus]
    end

    CONFIG --> TRAIN
    CONFIG --> SERVE
    MODEL --> TRAIN
    MODEL --> SERVE
    PREPROCESS --> SERVE
    TRAIN --> MLFLOW
    MLFLOW --> MINIO
    SERVE --> PROM
```

## Results

Measured on 2026-12-11 on a laptop CPU (Python 3.12, scikit-learn RandomForest, 100 trees, max depth 5, seed 42):

| What | Result |
|------|--------|
| Iris test accuracy (30 held-out samples, 80/20 split) | **0.933** |
| Iris train accuracy | 1.000 (small dataset, the gap shows mild overfitting) |
| Single-request predict latency, in process | ~32 ms with `n_jobs=-1`, ~11 ms with `n_jobs=1` |
| Test suite (`pytest tests/`) | 15 passed |
| Most important features | petal width 0.44, petal length 0.43 |

Honest scope: Iris is a toy dataset that proves the plumbing works end to end, not a modelling result. The next step (see TODO) replaces it with a fine-tuned German text classifier on public data.

Reproduce in 3 commands:

```bash
pip install -r requirements.txt
cp examples/iris/config.yaml config.yaml
pytest tests/ -q && make example-iris
```

## Installation

```bash
git clone https://github.com/VineethKumar7/ml-pipeline.git my-project
cd my-project
python setup.py   # interactive wizard, press Enter to accept defaults
make up           # MLflow, MinIO, Postgres, Prometheus, Grafana via docker compose
```

The wizard asks for project name, model name, framework (sklearn / pytorch / tensorflow), MLflow on/off, API port, workers and optional Kubernetes settings, then writes `config.yaml`.

| Setting | Default | Description |
|---------|---------|-------------|
| Project name | `ml-pipeline` | Project identifier |
| Model name | `my-model` | MLflow model registry name |
| Framework | `sklearn` | sklearn, pytorch, tensorflow |
| API port | `8000` | FastAPI server port |
| Workers | `4` | Uvicorn workers |
| MLflow port | `5000` | Tracking server |
| MinIO port | `9000` | S3-compatible storage |
| K8s replicas | `2-10` | Auto-scaling range |

## Quick start

```bash
make up
make example-iris
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

## Integrate Your Model

### 1. Implement the Interface

Edit `src/model.py`:

```python
class ModelWrapper:
    def __init__(self, config: dict):
        self.model = None
    
    def train(self, X, y, params: dict) -> dict:
        # Your training logic
        return {'accuracy': 0.95}
    
    def predict(self, features: list) -> dict:
        # Your inference logic
        return {'prediction': 1, 'probability': 0.92}
    
    def save(self, path: str):
        # Save model artifacts
        pass
    
    def load(self, path: str):
        # Load model artifacts
        pass
```

### 2. Train and Deploy

```bash
make train     # Train and register model
make serve     # Run API locally
make deploy-staging  # Deploy to Kubernetes (staging)
```

## Project Structure

```
my-project/
├── setup.py                 # Interactive setup wizard
├── config.yaml              # Generated configuration
├── docker-compose.yml       # MLflow + MinIO + Postgres
├── Makefile
│
├── src/
│   ├── model.py            # YOUR MODEL
│   ├── training/train.py   # Generic trainer
│   └── serving/main.py     # FastAPI server
│
├── examples/iris/          # Working example
├── docker/                 # Dockerfiles
├── k8s/                    # Kubernetes manifests
└── .github/workflows/      # CI/CD
```

## Commands

| Command | Description |
|---------|-------------|
| `python setup.py` | Run interactive setup |
| `make up` | Start infrastructure |
| `make down` | Stop infrastructure |
| `make train` | Train model |
| `make serve` | Run API locally |
| `make test` | Run tests |
| `make build` | Build Docker image |
| `make deploy-staging` | Deploy to staging |
| `make deploy-prod` | Deploy to production |

## CI/CD Pipeline

```mermaid
flowchart LR
    PR[Pull Request] --> TEST[Test]
    TEST --> BUILD[Build Image]
    BUILD --> PUSH[Push Registry]
    PUSH --> STG[Deploy Staging]
    STG -->|Approval| PROD[Deploy Production]
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Model inference |
| `/health` | GET | Health check |
| `/model/info` | GET | Model version |
| `/metrics` | GET | Prometheus metrics |

## TODO

- Replace Iris with a fine-tuned small German text classifier on public data, with MLflow runs, a Hugging Face model card and a drift check (planned for weeks 3 to 4).
- Single-row predictions are ~3x slower with `n_jobs=-1` because joblib starts workers per call; set `n_jobs=1` at inference time in `examples/iris/model.py`.
- CI installs an unpinned `ruff`; recent ruff versions report ~50 findings (mostly `UP006` typing style). Pin ruff and add a `[tool.ruff]` config in `pyproject.toml`, then fix the findings.
- Add load-test numbers (requests per second, p95 latency) for the Docker image.

## License

MIT
