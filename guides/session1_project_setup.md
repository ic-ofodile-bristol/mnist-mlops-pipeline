# Session 1 — From a research script to a project

**Goal:** turn one big training script into a clean, config-driven project that runs locally.

**You're done when:** `python train.py` trains the model, `python predict.py --image <file>` predicts, and the code lives in small modules on a Git branch.

---

## 1. Repo and environment

```bash
git switch -c feature/<your-branch>
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
```

`requirements.txt` (development):
```
torch
torchvision
pyyaml
pytest
pillow
```

Add a `.gitignore` so data and outputs never go into Git:
```
.venv/
__pycache__/
*.pyc
/data/
artifacts/
```

## 2. Target structure

```
configs/train.yaml     # all settings in one place
src/
  __init__.py
  config.py            # load the YAML
  data.py              # dataloaders
  model.py             # the network
  engine.py            # train_one_epoch, evaluate
  utils.py             # seed, device, logging
train.py               # entry point: train
evaluate.py            # entry point: evaluate a saved model
predict.py             # entry point: predict one image
test/                  # tests (Session 2)
```

Rule: **one job per file.** Entry points (`train.py`, …) only wire things together.

## 3. Config instead of hard-coded values

`configs/train.yaml`
```yaml
seed: 42
batch_size: 64
epochs: 3
learning_rate: 0.01
checkpoint_dir: artifacts/checkpoints
model_path: artifacts/model.pt
```

`src/config.py`
```python
import yaml

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)
```

## 4. The building blocks

- `src/data.py` — `get_dataloaders(batch_size)` returns train and test loaders.
- `src/model.py` — the network class (e.g. `SmallCNN`).
- `src/engine.py` — `train_one_epoch(model, loader, criterion, optimizer, device)` returns the loss; `evaluate(model, loader, device)` returns the accuracy.
- `src/utils.py`:
```python
def set_seed(seed):            # same results every run
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
```

## 5. Entry points

`train.py` (shape of it):
```python
cfg = load_config(args.config)
set_seed(cfg["seed"])
device = get_device()
train_loader, test_loader = get_dataloaders(cfg["batch_size"])
model = SmallCNN().to(device)
for epoch in range(cfg["epochs"]):
    loss = train_one_epoch(...)
    acc = evaluate(...)
torch.save(model.state_dict(), cfg["model_path"])
```

`predict.py` — load the model, open the image, apply **the same preprocessing as training**, print the class.

## 6. Run it

```bash
python train.py --config configs/train.yaml
python evaluate.py
python predict.py --image samples/<some-image>.png
```

## 7. Commit

```bash
git add <files>          # add by name, not "git add ."
git commit -m "Session 1: modular, config-driven training pipeline"
git push -u origin feature/<your-branch>
```

---

### Watch out
- **Preprocessing must be identical** in training and prediction (resize, `ToTensor`, `Normalize` with the same values). If not, predictions are wrong even though everything "works".
- Never commit `data/`, `artifacts/` or `.venv/`.
