# Session 3 — MLflow: experiments → model registry

**Goal:** every training run is recorded (settings, results, files), runs can be compared, and the chosen model is registered with an alias you can load by name.

**You're done when:** the MLflow UI shows your runs with params and metrics, the model has a version with alias `champion`, and `python predict.py --image ...` loads `models:/<name>@champion`.

---

## 1. Install and choose where MLflow stores things

```bash
pip install mlflow
```
We use a local SQLite file: `sqlite:///mlflow.db` (+ files in `mlruns/`). Add both to `.gitignore`.

## 2. Track runs in `train.py`

```python
import mlflow, mlflow.pytorch

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("mnist")

with mlflow.start_run():
    mlflow.log_params({"seed": cfg["seed"], "batch_size": cfg["batch_size"],
                       "learning_rate": cfg["learning_rate"], "epochs": cfg["epochs"]})
    for epoch in ...:
        ...
        mlflow.log_metrics({"loss": loss, "accuracy": accuracy}, step=epoch + 1)
        mlflow.log_artifact("artifacts/train.log")
    mlflow.pytorch.log_model(
        model,
        name="best_model",
        input_example=torch.randn(1, 1, 28, 28).numpy(),   # CIFAR-10: (1, 3, 32, 32)
        registered_model_name="mnist_best_model",
        serialization_format="pickle",
    )
```
- **Params** = settings (inputs). **Metrics** = results (can change per epoch). **Artifacts** = files.
- `registered_model_name` creates a **new version** in the registry on every run.

## 3. Look at runs

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000 → experiment `mnist` → select runs → **Compare**.

Run a few experiments by changing `configs/train.yaml` (e.g. learning rate) and compare.

## 4. Choose and promote a model (alias)

```bash
python -c "from mlflow import MlflowClient; c = MlflowClient('sqlite:///mlflow.db'); c.set_registered_model_alias('mnist_best_model', 'champion', '1')"
```
- **Version** = a fixed snapshot (1, 2, 3…).
- **Alias** = a movable label (`champion`) pointing to one version. To promote another model, move the alias — no code change.
- Pick the version to promote from the comparison (best accuracy), not blindly the latest.

## 5. Load by name for inference

`predict.py`
```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/mnist_best_model@champion")
model.eval()
```

## 6. Reproduce a run

`reproduce.py` reads the params of a past run and trains again with them:
```python
params = MlflowClient().get_run(run_id).data.params
# build a config from params → main(config_path)
```
Same params + same seed → (almost) the same metrics. That proves the pipeline is reproducible.

## 7. Commit

```bash
git commit -m "Session 3: MLflow tracking, registry, alias-based loading"
```

---

### Watch out
- `mlflow.db` and `mlruns/` are **local and git-ignored** — every machine has its own registry. A new machine needs `python train.py` + setting the alias again.
- Use the **same MLflow version** everywhere that reads the same `mlflow.db`, or you get `Can't locate revision ...`.
