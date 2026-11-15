# Session 4 — Serving the model with FastAPI

**Goal:** a web API that loads the registered model once and answers prediction requests, with health checks, validation and tests.

**You're done when:** `python -m uvicorn app:app` starts, `/health` → ok, `/ready` → ready, `/predict` returns the right class for a sample image, and the API tests pass.

---

## 1. Install

```bash
pip install fastapi uvicorn python-multipart
```
(`python-multipart` is needed for file uploads.)

## 2. `app.py` — the pieces

**Response schema** (what the API promises to return):
```python
class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
```

**Load the model once at startup** (not on every request):
```python
ml_models = {}

@asynccontextmanager
async def lifespan(app):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    ml_models["model"] = mlflow.pytorch.load_model(MODEL_URI)
    ml_models["model"].eval()
    logger.info("Model loaded from %s", MODEL_URI)
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)
```

**Health and readiness:**
```python
@app.get("/health")            # liveness: the process is up
def health():
    return {"status": "ok"}

@app.get("/ready")             # readiness: the model is loaded
def ready():
    if "model" not in ml_models:          # same key as in lifespan!
        raise HTTPException(503, "Model not loaded")
    return {"status": "ready"}
```

**Prediction:**
```python
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile):
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(400, "File must be a PNG or JPEG image")
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("L").resize((28, 28))
    except Exception:
        raise HTTPException(400, "Uploaded file is not a valid image")
    tensor = transforms.ToTensor()(image).unsqueeze(0)     # + Normalize if training used it
    with torch.no_grad():
        probs = torch.softmax(ml_models["model"](tensor), dim=1)
        confidence, prediction = torch.max(probs, dim=1)
    return PredictionResponse(prediction=int(prediction), confidence=float(confidence))
```
CIFAR-10: `.convert("RGB").resize((32, 32))` **and the same `Normalize(...)` as training**.

## 3. Run and try it

```bash
python -m uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs (auto-generated, "Try it out"), or:
```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl -F "file=@samples/sample_0_label7.png;type=image/png" http://127.0.0.1:8000/predict
curl -F "file=@README.md;type=text/plain" http://127.0.0.1:8000/predict     # → 400
```

## 4. API tests — `test/test_api.py`

```python
@pytest.fixture
def client():
    with TestClient(app) as c:      # "with" runs lifespan → model loads
        yield c

def test_health(client): ...
def test_predict_happy_path(client):
    # real sample with a KNOWN label → assert the predicted class is right
def test_predict_rejects_non_image(client):
    # text file → 400
```
Use real images with known labels (`export_sample.py` saves a few test images to `samples/`). A plain red square only proves "it returns something".

```bash
python -m pytest -v
```

## 5. Commit

```bash
git commit -m "Session 4: FastAPI inference service and API tests"
```

---

### Watch out
- `/ready` must check the **same dictionary key** the model is stored under, otherwise it returns 503 while `/predict` works.
- **Sync vs batch:** this API answers one request at a time (synchronous, low latency). Scoring millions of images overnight = batch job, not an API.
