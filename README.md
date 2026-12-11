# Emotion Classification in Persian Text

Fine-tuned transformer models that assign one of seven emotion labels (`ANGRY, FEAR, HAPPY, HATE, OTHER, SAD, SURPRISE`)
to a short, mostly informal Persian text, served as a **real-time API with a small web page**.

The repository holds the serving code. The training, evaluation and the study behind every design decision are in the
notebook `notebooks/emotion-classification-in-persian-text.ipynb` (copy it into the `notebooks/` folder).

## Results

All numbers come from **one evaluation on a held-out test file** (1,151 texts) that was not used for any decision; the
systems below were fixed before the test labels were looked at. Macro-averaged F1, 95% bootstrap intervals over the test texts.
Source: section 7 of the notebook (`test_metrics.json`).
<!-- Regenerate the numbers with `python scripts/results_table.py models/test_metrics.json` after every run of the notebook. -->

| System | Test macro-F1 | 95% interval | Accuracy |
|---|---|---|---|
| TF-IDF + logistic regression | 0.485 | 0.449 – 0.516 | 0.506 |
| ParsBERT v1 + original cleaning (the starting point of this project, retrained under the same protocol) | 0.612 | 0.580 – 0.643 | 0.632 |
| **Fast mode**: FaBERT + character normalisation | 0.733 | 0.700 – 0.761 | 0.742 |
| **Accurate mode**: FaBERT + TookaBERT-Large, probabilities averaged | 0.760 | 0.728 – 0.789 | 0.772 |

Paired bootstrap on the same test texts: fast mode vs the starting point +0.120 (0.093 to 0.150); accurate mode vs fast mode
+0.027 (0.013 to 0.042).

Things worth knowing when reading these numbers:

* **The earlier numbers of this project were optimistic.** The first version reported a score selected on the test file
  (the epoch with the best test score) and a README figure that could not be reproduced. Retrained with fixed epochs and no
  selection on test data, the same approach scores 0.612.
* **Cross-validation on the training file does not predict the test score exactly**: the class mix and the texts differ
  (the test file has more hashtags, Latin letters and digits, and longer texts). The classical baseline and the old pipeline lose
  the most on the test file; the new models lose much less.
* **TookaBERT-Large alone scored about as high as the accurate mode on the test file** (0.761 on average over three seeds,
  against 0.764 for the three-seed ensemble). The two modes were defined before the test file was scored and are reported
  as defined; the single large model is not offered as a mode because choosing it after seeing the test results would use
  test information.
* The seed matters: the standard deviation of the test macro-F1 across three seeds is about 0.01 for each model.
* **Where the errors are**: 22.8% of the test texts are misclassified by the accurate mode, mostly confusions with the catch-all class
  OTHER (HAPPY to OTHER is the most frequent). Texts with hashtags are harder (macro-F1 0.692 against 0.776 without hashtags), and the
  test file contains more of them than the training file.
* **Reproducibility**: running the notebook again with the same seeds on Kaggle reproduced every test number above to four decimals.
  Training takes about 3 minutes per base-size model and 8 minutes for TookaBERT-Large on a Kaggle T4 (three seeds each: about 45 minutes).

## How it works

1. **Preprocessing** (`app/preprocess.py`, the same file the training notebook writes; the server compares its fingerprint with the one stored in `test_metrics.json` and reports a mismatch in `/model-info`, in the log and on the web page): character normalisation only. Arabic
   kaf and yeh become the Persian letters, digits become Persian digits, tatweel and diacritics are removed, `#word_word`
   becomes `word word`, URLs and @mentions are removed. The colloquial wording, punctuation, elongated letters, Latin letters and
   profanity are kept, because they carry emotion. The notebook shows that this step clearly improves the models.
2. **Models** (folder `models/`): `fabert` (fast mode) and `tooka_large` (accurate mode = average of the two models'
   probabilities), each the seed-42 model of the notebook, fine-tuned for 4 epochs on all training texts.
3. **API**: FastAPI. The label names come from the model's own configuration, not from a hard-coded list.

## Quick start

You need the fine-tuned models in `models/` (see [`models/README.md`](models/README.md)). Then, with Docker:

```bash
docker compose up --build
# web page:   http://localhost:8000/
# API docs:   http://localhost:8000/docs
```

If port 8000 is already used on your machine, choose another one: `PORT=8010 docker compose up --build` (Docker) or `uvicorn app.main:app --port 8010` (without Docker); then open that port instead.

Without Docker (Python 3.9 or newer; 3.11 is what the Docker image uses):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0        # on Linux without a GPU add: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "امروز قبول شدم، خیلی خوشحالم!", "mode": "fast"}'
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | the web page (right-to-left, results update while you type) |
| `POST /predict` | `{"text": str, "mode": "fast" or "accurate"}` returns the label, the confidence, all seven probabilities, the preprocessed text and the latency |
| `POST /predict/batch` | the same for up to 32 texts |
| `GET /health` | 200 when at least the fast mode is available, 503 otherwise (used by the Docker health check) |
| `GET /model-info` | modes, labels, maximum length and, if `models/test_metrics.json` exists, the measured test results |

Texts are limited to 2,000 characters (the models read at most 128 tokens). A text that has no content left after
preprocessing (for example only a URL) is rejected with 422. A mode whose model is not loaded answers 503.

## Design decisions

* **FastAPI instead of Django.** The service has no database, no users and no templates beyond one static page; it is a model behind
  an HTTP interface, so a small framework with request validation and generated API documentation is enough.
* **One preprocessing file for training and serving**, to avoid training/serving mismatch (the first version of this
  project fed raw text to the app although the model had been trained on cleaned text).
* **The two modes were fixed in advance** (see Results), and the server offers exactly those.
* **Weights are not in git**: they are large and have their own licenses. They are mounted into the container.
* **Request texts are not logged.** One forward pass runs at a time, so latency stays predictable on a small CPU.
* **The core logic (`app/core.py`) does not depend on torch or on the web framework**, so it is tested with fake models.

## Limitations and responsible use

* Emotion labels of short texts are noisy: the catch-all class OTHER is confused with every other class, and a part of the
  errors is probably label noise.
* The models were trained on one collection of short Persian texts of mixed origin (for example tweets and product reviews).
  Other registers, dialects and platforms were not evaluated. Emojis are almost absent from the training data; their effect is unknown.
* The output is a statistical estimate. **Do not use it to make decisions about people.**
* Latency was not benchmarked in the notebook. Measure it on your hardware with `python scripts/benchmark.py`; plan for a few GB of RAM
  for the accurate mode, which loads a model of about 350 million parameters next to the base model.
* The server has no authentication and no rate limiting; add them before exposing it publicly.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q          # fake models: no torch, no weights needed
```

`.github/workflows/ci.yml` runs the tests and builds the Docker image on every push.

```
app/            FastAPI application (main.py), prediction logic (core.py), model loading (loader.py, backends.py),
                preprocessing (preprocess.py), request/response models (schemas.py), web page (static/)
tests/          unit and API tests with fake models
scripts/        benchmark.py (latency of a running server), download_models.py (models from the Hugging Face Hub)
models/         put the fine-tuned models here (not in git)
notebooks/      the training and evaluation notebook
```

## Data and licenses

* **Code**: GNU General Public License v3.0 (see `LICENSE`).
* **Data**: not included. The dataset was provided to the author by a third party; its original source and license are not
  documented here. Do not redistribute it without checking them.
* **Pre-trained base models**: FaBERT (`sbunlp/fabert`), TookaBERT-Large (`PartAI/TookaBERT-Large`) and ParsBERT
  (`HooshvareLab/bert-base-parsbert-uncased`) have their own licenses. Check them before redistributing fine-tuned weights.
