# Session 5 — Docker: package the API

**Goal:** the API + model + Python + libraries in one image that runs the same anywhere.

**You're done when:** `docker compose up -d --build` starts the API and `/ready` and `/predict` work from the container.

---

## 1. Key ideas

- **Image** = the package (like a class). **Container** = a running copy (like an object).
- **Dockerfile** = the recipe. Each line = a cached **layer**.
- The container has its own Python and libraries → no more "works in one terminal, fails in another".

## 2. Export the model to a folder

`mlflow.db` stores absolute paths of your laptop → it doesn't work inside Linux. Export the champion to a self-contained folder:
```bash
python -c "import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); print(mlflow.artifacts.download_artifacts('models:/mnist_best_model@champion', dst_path='model'))"
python -c "import mlflow.pytorch; print(type(mlflow.pytorch.load_model('model')).__name__)"
```
`model/` = `MLmodel` (how to load) + `data/model.pth` (the model) + environment files.

## 3. Make the model location configurable

`app.py`
```python
import os
MODEL_URI = os.getenv("MODEL_URI", "models:/mnist_best_model@champion")
```
- Locally: registry (default). In Docker: `MODEL_URI=/app/model`.
- Test: `MODEL_URI=model python -m uvicorn app:app` → log says `Model loaded from model`.

## 4. Serving requirements — `requirements-serve.txt`

Only what the API needs, **pinned** to the versions you tested (pickled models break with different versions):
```bash
pip freeze | grep -iE "^(torch|torchvision|mlflow|fastapi|uvicorn|python-multipart|pillow|numpy|cloudpickle)=="
```
Paste the output into `requirements-serve.txt` (remove any `+cpu` suffix).

## 5. `.dockerignore`

```
.git
.venv
__pycache__/
*.pyc
.pytest_cache/
data/
mlruns/
mlflow.db
artifacts/
samples/
test/
.env
```
Keeps the build fast and keeps broken-path files and secrets out of the image. `model/`, `src/`, `app.py` stay in.

## 6. `Dockerfile`

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_URI=/app/model

WORKDIR /app

RUN pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY model/ model/
COPY src/ src/
COPY app.py .

RUN useradd --create-home appuser && mkdir artifacts && chown appuser artifacts
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```
- `FROM` Python version = the one the model was saved with (see `model/python_env.yaml`).
- torch alone from the **CPU index** → much smaller image.
- Order: least-changing first → editing `app.py` rebuilds in seconds.
- `src/` is needed: the pickled model refers to your model class in `src/model.py`.
- `USER appuser` → not running as root.
- `--host 0.0.0.0` → reachable from outside the container.

## 7. Build and run

```bash
docker build -t mnist-api:0.1 .
docker images mnist-api
docker run -d --rm -p 8000:8000 --name mnist-api mnist-api:0.1
docker logs mnist-api                # "Model loaded from /app/model"
curl http://127.0.0.1:8000/ready
docker stop mnist-api
```
`-p host:container` · `-d` background · `--rm` delete when stopped.

## 8. Swap the model at run time (env var + volume)

Export another version first (and add `model_v2/` to `.dockerignore`):
```bash
python -c "import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); mlflow.artifacts.download_artifacts('models:/mnist_best_model/2', dst_path='model_v2')"
```
Then run the **same image** with it mounted:
```bash
docker run -d --rm -p 8000:8000 \
  -v "$(pwd)/model_v2:/models/v2:ro" -e MODEL_URI=/models/v2 \
  --name mnist-api mnist-api:0.1
```
Same image, different model, no rebuild. `-e` overrides `ENV`; `-v` mounts a folder read-only.

## 9. Docker Compose

`compose.yaml`
```yaml
services:
  api:
    build: .
    image: mnist-api:0.2
    ports:
      - "8000:8000"
    environment:
      MODEL_URI: /app/model
```
```bash
docker compose up -d --build
docker compose ps
docker compose logs api
docker compose down
```

## 10. Build for AWS (Mac only)

Macs with Apple chips build **ARM** images; AWS servers are usually **x86**:
```bash
docker buildx build --platform linux/amd64 -t mnist-api:amd64 .
docker image inspect mnist-api:amd64 --format '{{.Os}}/{{.Architecture}}'   # linux/amd64
```

## 11. Commit

```bash
git commit -m "Session 5: Dockerfile, serving requirements, compose"
```

---

### Watch out
- **Port already in use** → another container still runs on 8000: `docker ps -a`, then `docker stop <name>`.
- `docker compose ps` empty → `docker compose ps -a` shows containers that failed to start.
- "pull access denied" for a local image = wrong name/tag → check `docker images`.
- Clean up disk now and then: `docker system prune -a`.
