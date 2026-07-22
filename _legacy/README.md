# _legacy — original research code

This is the initial exploration that seeded the project: TF-IDF + Naive Bayes,
a CNN, and a Bidirectional LSTM for AI-generated-text classification, plus the
preprocessing/feature code and the analysis notebook.

It is **kept for reference and training only** — it is not part of the shipped
application. The monorepo migrates it as follows (see
[`docs/research-software_engineer.md`](../docs/research-software_engineer.md) §6, §15):

| Legacy file | Migrates to |
|-------------|-------------|
| `utils.py` (cleaning, tokenizing, TF-IDF, embeddings) | `backend/app/infrastructure/preprocessing/` |
| `ml.py` → `NaiveBayes` | `backend/app/infrastructure/detectors/naive_bayes.py` (adapter) |
| `ml.py` → `CNN`, `LSTMClassifier` | future `detectors/cnn.py`, `detectors/lstm.py` adapters |
| `analysis_notebook.ipynb` | stays here / `research/` — offline training & evaluation |

Trained artifacts exported from this code (fitted vectorizer + model weights)
belong in `backend/artifacts/`, versioned, and are loaded by the detector
adapters at inference time. **Training never runs inside the request path.**
