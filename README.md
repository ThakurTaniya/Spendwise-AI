# SpendWise AI – Intelligent Student Financial Analysis and Management Platform
<!-- Smart Budging and financial ai -->

One Flask website that combines **Machine Learning** (your notebook's four regression models), **Generative AI**
(Google Gemini via LangChain) and **RAG** (PDF → chunks → Gemini embeddings → ChromaDB → grounded answers).

```
SpendWise-AI/
├── app.py                  Flask app + all routes
├── config.py               Settings read from .env
├── train_model.py          Trains the models (mirrors the final, leak-free part of your notebook)
├── requirements.txt  .env.example  README.md
├── data/student_spending.csv
├── models/                 Created by train_model.py (best_model.pkl, all_models.pkl, model_metadata.json)
├── services/
│   ├── ml_service.py           load models, validate inputs, predict
│   ├── analytics_service.py    all dashboard / analytics numbers (Pandas)
│   ├── budget_service.py       budget maths (Python, not the LLM)
│   ├── gemini_service.py       Gemini through LangChain (prompts, history, error mapping)
│   ├── assistant_service.py    builds the context: profile + dataset + ML prediction + RAG
│   ├── rag_service.py          chunking, embeddings, ChromaDB, retrieval, delete
│   ├── document_service.py     safe PDF upload + PyMuPDF text extraction
│   ├── db.py  constants.py  utils.py  errors.py
├── templates/  static/{css,js}/   The website (Chart.js is bundled locally)
├── scripts/check_gemini.py        Lists the Gemini model names your key can use
├── uploads/  chroma_db/  instance/ Created/used at run time
└── tests/                         64 automated tests (run offline)
```

## 1. Windows setup (PowerShell)

1. **Install Python 3.12** from <https://www.python.org/downloads/> – tick **"Add python.exe to PATH"** in the installer.
   (3.11–3.13 work; pandas 3 needs 3.11 or newer.) Install **VS Code** from <https://code.visualstudio.com/> and its *Python* extension.
2. **Unzip** `SpendWise-AI.zip` somewhere simple, e.g. `C:\Users\<you>\SpendWise-AI`.
3. **Open the folder in VS Code:** *File → Open Folder…* → choose `SpendWise-AI`. Open a terminal: *Terminal → New Terminal* (PowerShell).
4. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell says scripts are disabled, run this once, then activate again:
   `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.
   You should now see `(venv)` at the start of the prompt.
5. **Install dependencies** (takes a few minutes):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. **Dataset:** it is already at `data\student_spending.csv`. If you replace it, keep the same column names and file name.
7. **Train the ML models** (takes ~10 seconds):
   ```powershell
   python train_model.py
   ```
   You will see MAE / RMSE / R² for the four models and the selected best model. This creates the files in `models\`.

## 2. Gemini API key

1. Open <https://aistudio.google.com/apikey>, sign in with a Google account and click **Create API key**. Copy it.
2. In the project folder create your private settings file:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
3. Replace `your_gemini_api_key_here` with your key, save, close. **Never share or upload `.env`** (it is already in `.gitignore`).
4. Model names change over time. Check which ones your key can use:
   ```powershell
   python scripts/check_gemini.py
   ```
   If the chat or embedding model in `.env` is not listed, copy a listed name into `GEMINI_CHAT_MODEL` / `GEMINI_EMBEDDING_MODEL`.
   (If you change the embedding model later, upload your PDFs again – each embedding model uses its own Chroma collection.)

## 3. Run

```powershell
python app.py
```
Open **<http://127.0.0.1:5000>** in your browser. Stop the server with `Ctrl + C`.

**ChromaDB needs no setup.** The `chroma_db\` folder is filled automatically when you upload your first PDF and the data persists between runs.

## 4. Using the site

| Page | URL | What it does |
|---|---|---|
| Home | `/` | Introduction |
| Dashboard | `/dashboard` | KPIs, charts, insights, filters, AI summary (from the CSV) |
| Expense Prediction | `/prediction` | Form → saved model → prediction (POST `/predict`) |
| Spending Analytics | `/analytics` | Compare categories by major / year / gender / payment method |
| AI Assistant | `/assistant` | Chat (POST `/rag-chat`), your numbers, PDF upload (POST `/upload-document`) |
| Budget Generator | `/budget` | Budget (POST `/budget/generate`), HTML/CSV export (POST `/budget/export`) |
| Model Performance | `/model-performance` | Metrics, comparison, permutation importance |
| About | `/about` | Methodology, RAG architecture, limitations |

Try RAG: *AI Assistant → Documents* → upload a text-based PDF (a personal-finance guide) → ask a question about it. Cited sources
(document + page + similarity) appear under the answer. Ask something the PDF does not cover and the app tells you nothing relevant was found.

## 5. Tests

```powershell
python -m pytest -q
```
The tests run **offline** with a fake LLM and fake embeddings, so they verify the application's logic and wiring (ML numbers match your notebook,
validation, PDF extraction, chunking, ChromaDB storage/retrieval/deletion, context building, budget maths, error handling, routes).
They do **not** call Gemini, so they cannot judge answer quality or the quality of real Gemini embeddings.

## 6. Important things to know (honest limitations)

* **The ML model has no predictive power on this dataset.** All four models score R² ≤ 0 on the test set (best: Linear Regression, R² = −0.032),
  i.e. no better than predicting the average. The inputs (age, income, aid, gender, year, major, payment method) do not explain total expenses; the
  dataset looks synthetic. The earlier R² = 1.0 in the notebook is target leakage (it used the 10 expense columns that sum to the target). The website
  says this openly on the Prediction and Model Performance pages. For a better model you need a dataset with real predictors.
* **Currency/period:** the dataset does not state either. `₹` is only a display symbol (change `CURRENCY_SYMBOL` in `.env`). Tuition looks like a per-term
  cost, so dataset totals are not comparable with a monthly income; the app compares **percentage shares** instead.
* **Scanned PDFs** (images of text) are rejected with a message – OCR is not included.
* **RAG distance threshold** (`RAG_MAX_DISTANCE`, default 0.65) is a sensible starting value, not tuned for your documents. Each source shows its similarity
  score; raise or lower the threshold in `.env` if too few/many excerpts are used.
* Chat history and document records are stored in `instance\spendwise.db`; there are no user accounts, so it is meant for single-user/local use.
* AI answers can be wrong. The app gives educational guidance, not professional financial advice.

## Troubleshooting

* *"Trained models were not found"* → run `python train_model.py`.
* *"GOOGLE_API_KEY is not set"* → create `.env` (step 2) and restart `python app.py`.
* *"model name was not accepted"* → run `python scripts/check_gemini.py` and update `.env`.
* *pip fails building a package* → make sure you use Python 3.11–3.13 (64-bit); upgrade pip first.
* *Port 5000 in use* → edit the port at the bottom of `app.py`.
