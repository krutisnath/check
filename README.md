# 🌸 Iris Classifier — ML Project with `.gitattributes`

A minimal machine-learning project that shows how to configure
**`.gitattributes`** properly for a Python/scikit-learn repo.

---

## Project Structure

```
ml-project/
├── .gitattributes       ← the star of the show
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   └── iris_classifier.py
├── notebooks/           ← Jupyter notebooks (tracked with nbdime diff)
├── data/                ← CSVs tracked via Git LFS
└── models/              ← .joblib / .pkl weights tracked via Git LFS
```

---

## What `.gitattributes` Does Here

### 1 — Line-ending normalization
```gitattributes
*       text=auto eol=lf
*.py    text eol=lf
*.bat   text eol=crlf   # Windows batch files keep CRLF
```
Ensures every developer (Windows, macOS, Linux) checks out the same
line endings → **no spurious diffs** in training scripts.

### 2 — Binary file markers
```gitattributes
*.pkl       binary
*.pt        binary
*.npy       binary
```
Prevents Git from attempting text diffs or merges on model weights
and NumPy arrays, which would corrupt them.

### 3 — Git LFS for large files
```gitattributes
*.joblib    filter=lfs diff=lfs merge=lfs -text
*.parquet   filter=lfs diff=lfs merge=lfs -text
*.csv       filter=lfs diff=lfs merge=lfs -text
```
Large datasets and model weights are **stored outside** the main Git
object store via [Git LFS](https://git-lfs.com), keeping the repo
clone fast.

### 4 — Notebook diffs with nbdime
```gitattributes
*.ipynb   diff=jupyternotebook merge=jupyternotebook
```
Uses [nbdime](https://nbdime.readthedocs.io) to produce human-readable
diffs for Jupyter notebooks instead of raw JSON noise.

### 5 — GitHub Linguist overrides
```gitattributes
notebooks/**          linguist-documentation
data/**               linguist-generated=true
src/**/*.py           linguist-detectable=true
```
Tells GitHub's language detector what counts toward the repo's
language bar — so it shows **Python**, not notebook JSON.

---

## Quick Start

```bash
# 1. Clone and install deps
git clone https://github.com/you/ml-project
cd ml-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) set up Git LFS
git lfs install

# 3. (Optional) set up nbdime notebook diffs
nbdime config-git --enable

# 4. Train the model
python src/iris_classifier.py
```

After running you'll find:
- `models/iris_svm.joblib` — trained SVM pipeline (→ Git LFS)
- `models/metrics.json`    — accuracy / F1 scores (→ normal Git)
- `data/predictions.csv`   — per-sample predictions (→ Git LFS)

---

## Why `.gitattributes` Matters for ML

| Problem | Without `.gitattributes` | With `.gitattributes` |
|---|---|---|
| Model weights | Git tries to text-diff .pkl → corrupt merge | Marked binary / sent to LFS |
| Notebooks | Giant JSON diffs, impossible to review | nbdime renders cell-level diffs |
| Cross-platform | CRLF/LF conflicts in scripts | Normalized to LF everywhere |
| Slow clones | Full dataset history in repo | LFS pointer files only |
| GitHub language bar | Shows Jupyter as primary language | Shows Python |
