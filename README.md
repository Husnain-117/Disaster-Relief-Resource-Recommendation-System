# 🚨 Disaster Relief Resource Recommendation System

AI system that matches **disaster help requests** to the **best available resources** (food, shelter, medical, etc.) using a **hybrid recommendation engine** and a **Streamlit dashboard**.

---

## 🎯 What This Project Does (Beginner-Friendly)

Imagine a flood:
- Many people send **requests for help** (food, shelter, medical).
- NGOs have **limited trucks and supplies** in different cities.
- Manually deciding “which resource should go where” is **slow and error-prone**.

This project:
- Reads a table of **requests** and **resources**.
- Calculates **how urgent** each request is (using urgency + sentiment).
- Checks **how close** each resource is (using city coordinates and Haversine distance).
- Checks **type match** (food → food, medical → medical, etc.).
- Produces a **ranked list of best resources** for each request, with **explanations**.
- Shows all of this in a **Streamlit dashboard for judges/operators**.

In short: **“Which truck should go to which request, and why?”**

---

## 🏗️ Technical Stack

- **Data Processing**: pandas, numpy
- **Machine Learning / Similarity**: scikit-learn (cosine similarity, scaling)
- **Visualization**: plotly, seaborn, matplotlib
- **Dashboard / UI**: Streamlit

No deep learning is used here on purpose – with ~100 records, a **hybrid classical approach** is more stable and explainable.

---

## 📁 Project Structure

```
CharityGala/
├── data/
│   ├── raw/                    # Original dataset (disaster_data.csv)
│   └── processed/              # Cleaned & feature-engineered data
├── src/
│   ├── preprocessing.py        # Data & feature engineering pipeline
│   ├── recommender.py          # Rule-based, ML-based, and Hybrid recommenders
│   ├── evaluation.py           # Precision@K, Hit Rate, MRR comparisons
│   └── utils.py                # Location, time, scoring utilities
├── app/
│   ├── dashboard.py            # Main Streamlit multi-page dashboard
│   └── streamlit_app.py        # Wrapper/entry for Streamlit (if needed)
├── results/
│   ├── figures/                # Charts & visualizations
│   └── metrics/                # Evaluation summaries
├── notebooks/
│   └── main_analysis.ipynb     # EDA and sanity checks (optional)
├── FINAL_REPORT.tex            # Full technical report (LaTeX)
├── REPORT.md                   # Human-readable project report
├── JUDGES_PACKAGE.md           # One-pager summary for judges
└── requirements.txt            # Python dependencies
```

---

## 🚀 How to Run (Step by Step)

From the `CharityGala/` folder:

```bash
# 1. (Optional but recommended) create & activate virtual env
python -m venv venv
venv\Scripts\activate  # on Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. (If needed) download or regenerate data
python download_data.py

# 4. Run preprocessing & feature engineering (if not already run)
python src/preprocessing.py

# 5. Run evaluation of all recommenders (Rule / ML / Hybrid)
python src/evaluation.py

# 6. Launch Streamlit dashboard
streamlit run app/dashboard.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

---

## 🧠 How the Recommendation Logic Works

### 1) Features We Use

For each request and resource we engineer **~42 features** from 8 raw columns, including:
- **Urgency features**: level (1–5), normalized urgency, high-distress flag.
- **Sentiment features**: sentiment score, polarity, strength.
- **Location features**: city coordinates, distance, location density.
- **Temporal features**: request age in hours, temporal decay.
- **Resource features**: capacity, type match, adequacy.

### 2) Rule-Based Recommender

Scores each resource for a given request using a **weighted formula**:

```text
final_score = 0.35 × urgency
            + 0.30 × type_match
            + 0.25 × proximity
            + 0.10 × temporal_decay
```

- **Urgency**: boosts high-urgency and high-distress cases.
- **Type match**: perfect food→food gets higher score than partial matches.
- **Proximity**: closer cities (smaller Haversine distance) get higher score.
- **Temporal decay**: newer requests get slightly higher priority.

This method is **fully explainable** and gives 100% hit rate in our tests.

### 3) ML-Based Recommender (Cosine Similarity)

- Converts each request and resource into a **feature vector**.
- Normalizes features with `StandardScaler`.
- Uses **cosine similarity** to find resources whose feature patterns are close to the request.

This captures interactions and patterns that simple rules might miss.

### 4) Hybrid Recommender (Recommended)

Combines both worlds:

```text
hybrid_score = 0.6 × rule_score + 0.4 × ml_score
```

- Keeps **explainability** from rule-based.
- Gains **pattern recognition** from ML-based.
- Achieves strong balance in evaluation metrics.

---

## 📊 Evaluation Metrics (What We Measure)

We compare Rule-Based, ML-Based, and Hybrid using:

- **Precision@K** – Of the top K recommendations, what fraction are actually good?
- **Hit Rate@K** – Does at least one good recommendation appear in the top K?
- **MRR (Mean Reciprocal Rank)** – How high is the first correct match on average?

In our sample dataset:
- Rule-Based and Hybrid achieve **100% Hit Rate**.
- Rule-Based gives **very high Precision@5 and MRR**.
- Hybrid trades a little precision for better robustness across different cases.

---

## 🏆 How This Aligns With Judging Criteria

| Criterion | How This Project Delivers |
|-----------|---------------------------|
| **Creativity (25%)** | Hybrid recommendation (Rule + ML), explainable scoring, scenario analysis via dashboard |
| **Feasibility (25%)** | Small, clean codebase, simple dependencies, easily deployable Streamlit app |
| **Technical Logic (25%)** | Proper feature engineering, clear scoring formulas, evaluation with ranking metrics |
| **Presentation (25%)** | Multi-page dashboard, final report (LaTeX + Markdown), judges package document |

---

## 👥 Team Placeholder

- [Member 1]
- [Member 2]
- [Member 3]

---

**Built for impact. Designed to save lives.** 🚁
