# Semantic Search and Question Answering over a Personal Academic Corpus

A bilingual (**French & English**) semantic search and extractive question-answering (QA) system built over a personal academic archive spanning **8 semesters (`S1`–`S8`)** and **40 subjects**. Given a natural-language question, the system retrieves the most relevant course passages using multilingual dense embeddings and extracts a direct answer span from the top passages via a FastAPI web application.

---

## Key Features

- **Bilingual Corpus & Queries**: Supports French (`fr`) and English (`en`) queries and documents in a unified embedding space.
- **Multi-Format Ingestion & OCR**: Extracts text from PDFs, PowerPoint decks (`.pptx`), and Word documents (`.docx`), with Tesseract OCR fallback for scanned/image-only files.
- **Comparative Feature & Retrieval Benchmarking**: Evaluates BoW, TF-IDF, BM25, Word2Vec, GloVe (EN), mBERT, Multilingual MiniLM, Multilingual E5-base, and Hybrid BM25 + E5-base (RRF).
- **Two-Stage Retrieve & Read Pipeline**:
  - **Retriever**: `intfloat/multilingual-e5-base` (512-token context, L2-normalized cosine similarity) over `14,166` pre-embedded passages.
  - **Reader**: `deepset/xlm-roberta-base-squad2` extractive QA over the top 3 retrieved passages (`N_READ = 3`, sliding window `max_length=512`, `stride=128`).
- **Interactive Web UI & REST API**: FastAPI backend (`app/main.py`) serving a single-page HTML/JS interface (`app/index.html`) with semester (`S1`–`S8`), language (`fr`/`en`), and top-`k` (`1`–`20`) filters.

---

## Project Structure

```text
.
├── app/
│   ├── index.html                   # Single-page search & QA frontend
│   └── main.py                      # FastAPI backend (/ and POST /search)
├── src/
│   ├── __init__.py
│   ├── preprocess.py                # Query-time cleaning, language detection, spaCy lemmatization & Snowball stemming
│   └── search.py                    # SearchEngine (E5-base retriever + XLM-R extractive QA reader)
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Raw document inventory & format/language exploration
│   ├── 02_data_preparation.ipynb    # Text extraction, OCR fallback, chunking, cleaning & normalization
│   ├── 03_feature_representation.ipynb # BoW, TF-IDF, Word2Vec, GloVe, and mBERT representations + t-SNE/PCA
│   ├── 04_modeling_evaluation.ipynb # Retrieval & QA benchmarking, config selection (best_config.json)
│   └── eval_candidates.ipynb        # Evaluation question/candidate curation
├── tests/
│   └── test_app.py                  # End-to-end FastAPI TestClient suite (19 tests incl. parametrized validation)
├── docs/                            # Project phase reports (01–06 .docx) & Project-Documentation.pdf
├── Screenshots/                     # Visual outputs from exploration, preparation, features & modeling
├── data/                            # Gitignored local data artifacts
│   ├── raw/S1..S8/                  # Raw course materials (PDF, PPTX, DOCX, etc.)
│   ├── processed/                   # corpus_passages.csv, ocr_report.csv, dropped_files.csv, vocab_stats.csv
│   ├── features/                    # Precomputed matrices/vectors (TF-IDF, BoW, W2V, GloVe, mBERT, MiniLM, E5-base)
│   ├── models/                      # best_config.json
│   └── eval/                        # eval_candidates.csv, eval_qa.csv, results_retrieval.csv, results_qa.csv
├── requirements.txt
└── .gitignore
```

---

## Dataset & Corpus Summary

- **Raw Archive (`data/raw/S1`–`S8`)**: **620 files** (`1.26 GB`: 360 PDF, 132 DOCX, 79 IPYNB, 49 PPTX).
- **Filtering & OCR (`02_data_preparation.ipynb`)**: **16** non-course/empty files dropped, **13** scanned/low-text files (11 PDFs, 2 PPTX decks) recovered via Tesseract OCR (`fra+eng`), leaving **604** kept documents.
- **Chunking**: Documents are cleaned and split into **150-word passages** with a **30-word overlap** (`MIN_WORDS = 20`), deduplicated, and normalized with spaCy (`fr_core_news_sm`, `en_core_web_sm`) and NLTK Snowball stemmers.

The resulting processed corpus (`data/processed/corpus_passages.csv`) contains **14,166 passages** from **560 unique files** across **40 subjects** and **8 semesters**:

| Language | Passages | Total Lemmas | Vocabulary Size | Hapax Legomena |
| :--- | :---: | :---: | :---: | :---: |
| French (`fr`) | 9,000 | 664,987 | 22,528 | 6,182 |
| English (`en`) | 5,166 | 396,432 | 16,321 | 5,003 |
| **Total** | **14,166** | **1,061,419** | **23,264** *(combined)* | — |

**Passages per semester**: `S1`: 383 · `S2`: 1,092 · `S3`: 876 · `S4`: 472 · `S5`: 7,112 · `S6`: 1,064 · `S7`: 1,674 · `S8`: 1,493.  
**Evaluation Set (`data/eval/eval_qa.csv`)**: 80 questions (40 validation: 28 FR / 12 EN; 40 test: 22 FR / 18 EN) drawn across 34 subjects and all 8 semesters.

---

## Feature Representations & Benchmark Results

### 1. Feature Representations (`data/features/comparison_table.csv`)
- **BoW & TF-IDF**: `14,166 × 23,264` sparse matrices over corpus lemmas.
- **Word2Vec**: 100-dim dense vectors trained on corpus (`18,376`-word vocab).
- **GloVe**: 100-dim pretrained Wikipedia + Gigaword vectors (`5,166` EN passages).
- **mBERT (`bert-base-multilingual-cased`)**: 768-dim mean-pooled contextual embeddings.
- **Sentence Transformers**: `paraphrase-multilingual-MiniLM-L12-v2` (384-dim) & `intfloat/multilingual-e5-base` (768-dim).

### 2. Retrieval Evaluation (`data/eval/results_retrieval.csv`)
Evaluated on 40 validation and 40 test questions (`all` split):

| Approach | Val R@1 | Val R@5 | Val MRR | Test R@1 | Test R@5 | Test R@10 | Test MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF** | 0.300 | 0.700 | 0.479 | 0.475 | 0.825 | 0.900 | 0.627 |
| **BM25** (`k1=0.9, b=0.5`) | 0.375 | 0.700 | 0.537 | 0.550 | 0.875 | 0.925 | 0.676 |
| **Word2Vec** | 0.225 | 0.500 | 0.345 | 0.250 | 0.575 | 0.675 | 0.409 |
| **MiniLM-multi** | 0.175 | 0.375 | 0.272 | 0.200 | 0.475 | 0.500 | 0.322 |
| **E5-base** *(deployed)* | **0.475** | **0.875** | **0.662** | 0.575 | 0.800 | 0.875 | 0.683 |
| **Hybrid BM25 + E5-base** | **0.475** | 0.850 | 0.644 | **0.600** | 0.800 | 0.900 | **0.704** |

> `E5-base` was selected in `data/models/best_config.json` based on validation MRR (`0.662`) and R@5 (`0.875`).

### 3. Extractive QA Evaluation (`data/eval/results_qa.csv`)
Using `deepset/xlm-roberta-base-squad2`:

| Split | Setting | Exact Match (EM) | F1 | Contains |
| :--- | :--- | :---: | :---: | :---: |
| **Val** (40 Q) | Gold passage (reader only) | 0.275 | 0.568 | 0.750 |
| **Val** (40 Q) | Top-3 of E5-base (end-to-end) | 0.225 | 0.490 | 0.625 |
| **Test** (40 Q) | Gold passage (reader only) | 0.500 | 0.726 | 0.800 |
| **Test** (40 Q) | Top-3 of E5-base (end-to-end) | 0.375 | 0.558 | 0.625 |

---

## Setup & Installation

### Prerequisites
- **Python 3.11+**
- *(Optional)* **CUDA-capable GPU** for faster inference/embedding generation (falls back to CPU automatically)
- *(Optional, only if re-running `02_data_preparation.ipynb`)* **Tesseract OCR** system binary with `fra` and `eng` language data for `pytesseract`

### Install Dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note on PyTorch**: `requirements.txt` pins `torch==2.14.1`. If you need a specific CUDA build (e.g., `cu126` as used during development) or CPU-only wheel, install `torch` from [pytorch.org](https://pytorch.org/get-started/locally/) before or alongside `requirements.txt`.

---

## Running the Application

Start the FastAPI server from the project root (first startup loads `corpus_passages.csv`, `st_E5-base.npy`, `intfloat/multilingual-e5-base`, and `deepset/xlm-roberta-base-squad2`, taking ~20–30 s):

```bash
uvicorn app.main:app
```

Then open **http://127.0.0.1:8000** in your browser.

### API Endpoint

- **`GET /`**: Serves `app/index.html`.
- **`POST /search`**: Accepts JSON body:
  ```json
  {
    "query": "Qu'est-ce que HDFS ?",
    "k": 5,
    "semester": "S5",
    "lang": "fr"
  }
  ```
  - `query` *(required, string, ≤ 300 chars, must contain words)*
  - `k` *(optional, int `1`–`20`, default `5`)*
  - `semester` *(optional, `"S1"`–`"S8"` or `null`/`""`)*
  - `lang` *(optional, `"fr"` or `"en"` or `null`/`""`)*

---

## Running Tests

Run the integration test suite (uses real models via `fastapi.testclient.TestClient`):

```bash
python -m pytest tests -v
```
