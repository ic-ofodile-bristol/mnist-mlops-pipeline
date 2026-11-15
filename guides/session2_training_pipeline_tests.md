# Session 2 — Production training pipeline & tests

**Goal:** training that logs properly, can be stopped and resumed, handles errors, and is covered by tests.

**You're done when:** `python train.py --resume` continues from the last epoch, `artifacts/train.log` exists, and `python -m pytest -v` passes.

---

## 1. Logging (instead of `print`)

`src/utils.py`
```python
import logging
from pathlib import Path

def setup_logging(log_dir="artifacts"):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(Path(log_dir) / "train.log")],
        force=True,   # libraries like MLflow may set logging up first
    )
    return logging.getLogger("train")
```
Use `logger.info(...)` everywhere you used `print`.

## 2. Checkpoints (save + resume)

`src/checkpoint.py`
```python
def save_checkpoint(path, model, optimizer, epoch):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict()}, path)

def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt["epoch"]          # last completed epoch
```

In `train.py`:
```python
parser.add_argument("--resume", action="store_true")
...
start_epoch = 0
if resume and ckpt_path.exists():
    start_epoch = load_checkpoint(ckpt_path, model, optimizer) + 1
for epoch in range(start_epoch, cfg["epochs"]):
    ...
    save_checkpoint(ckpt_path, model, optimizer, epoch)
```
- Checkpoint = **model + optimizer + epoch** (to continue training).
- Best model = **model weights only** (to use it). Save it when accuracy improves.
- Resume only when asked (`--resume`), not silently.

## 3. Error handling

```python
try:
    for epoch in ...:
        ...
except KeyboardInterrupt:
    logger.warning("Training interrupted")
    raise
except Exception:
    logger.exception("Unexpected error during training")
    raise
```

## 4. Evaluation script

`evaluate.py` loads `cfg["model_path"]`, runs `evaluate()` on the **test** set and logs the accuracy.

## 5. Tests with pytest

`pyproject.toml`
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["test"]
```

`conftest.py` (shared fixtures — fake data, no download, fast):
```python
@pytest.fixture
def tiny_loader():
    images = torch.randn(8, 1, 28, 28)        # CIFAR-10: (8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    return DataLoader(TensorDataset(images, labels), batch_size=4)
```

| Test file | Checks |
|---|---|
| `test_config.py` | The YAML has the required keys |
| `test_model.py` | Output shape is `(batch, 10)` |
| `test_engine.py` | `train_one_epoch` returns a loss; `evaluate` returns 0–1 |
| `test_training_integration.py` | Train 1 epoch → save checkpoint → load into a **fresh** model → epoch matches |

```bash
python -m pytest -v
```
(`python -m pytest` = uses the pytest of your active venv.)

## 6. Run end to end

```bash
python train.py
python train.py --resume
python evaluate.py
```

## 7. Commit

```bash
git commit -m "Session 2: logging, checkpoint/resume, evaluation, tests"
```

---

### Watch out
- Run everything with the venv **active in that terminal**.
- A test that only checks "the output has the right shape" can pass while the model is wrong — also test behaviour (e.g. resume restores the epoch).
