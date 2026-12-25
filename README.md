# Customer Retention & Revenue Copilot

An executive-ready, single-file Streamlit application that unifies **SQL Revenue Analytics**, **Predictive Churn Modeling**, and **Policy-Grounded AI Retention Outreach** — designed for one-click deployment on Streamlit Community Cloud.

---

## Features

| Layer | Tab | What It Does |
| :--- | :--- | :--- |
| **Data Analyst** | **KPI Overview & SQL Analytics** | 4 executive KPI cards (Customers, Churn Rate, Monthly Revenue at Risk, Avg CLV), 4 interactive Plotly visuals, and a live SQLite query viewer with 4 analytical queries (CTEs, `NTILE` RFM segmentation, `RANK`/`SUM OVER` window functions). |
| **Data Scientist** | **Churn Predictor & Drivers** | Score any existing customer or enter a custom profile. Displays a churn probability gauge, risk tier (`Low` / `Medium` / `High`), top 5 per-customer risk drivers, and instant **Batch CSV Scoring** with template download and scored export. |
| **AI / ML Engineer** | **AI Retention Copilot** | Retrieves the most relevant clauses from 3 built-in company retention policy documents via TF-IDF + cosine similarity and generates a personalized, policy-cited retention email & offer. Uses **Gemini API** when `GEMINI_API_KEY` is set, or a built-in grounded rule-based engine with zero external setup. |
| **Architecture** | **Model Performance & Architecture** | Real train/test benchmark comparing **Logistic Regression**, **Random Forest**, and **XGBoost** (ROC-AUC, Precision, Recall, F1, Accuracy), interactive ROC curves, global feature importance, and downloadable `.joblib` model pipeline. |

---

## Tech Stack

- **UI & Hosting:** Streamlit (single-file `app.py`, Light & Dark mode friendly CSS)
- **Data & SQL Layer:** Pandas, NumPy, SQLite (`:memory:` built-in)
- **Visualization:** Plotly
- **Machine Learning & RAG:** Scikit-learn, XGBoost, Joblib, TF-IDF + Cosine Similarity
- **Optional LLM:** Google Gemini REST API via `requests` (with automatic grounded fallback)

---

## Repository Structure

```text
.
├── app.py              # Complete self-contained Streamlit application
├── requirements.txt    # Lightweight, pure-Python-friendly dependencies
├── README.md           # Project documentation & deployment guide
└── .gitignore          # Excludes venv, caches, .env, and secrets.toml
```

---

## Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the app:**
   ```bash
   streamlit run app.py
   ```

The app runs immediately out of the box with no database setup or API key required.

### Optional: Enable Live Gemini AI Responses

To enable Gemini-powered retention email generation instead of the built-in grounded policy engine, provide `GEMINI_API_KEY` via either:

- **Environment variable:**
  ```bash
  export GEMINI_API_KEY="your-api-key-here"
  ```
- **Streamlit secrets file (`.streamlit/secrets.toml`):**
  ```toml
  GEMINI_API_KEY = "your-api-key-here"
  ```

If the key is missing or unreachable, the app automatically falls back to its built-in policy-grounded template engine so the demo never fails.

---

## Deploy to Streamlit Community Cloud

1. Push these 4 files (`app.py`, `requirements.txt`, `README.md`, `.gitignore`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. *(Optional)* Open **Advanced settings -> Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your-api-key-here"
   ```
5. Click **Deploy**.
