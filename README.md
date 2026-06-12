# 🛒 Customer Segmentation & Sentiment Analysis

Two machine learning projects covering **unsupervised learning** and **natural language processing (NLP)** — the two core ML areas not addressed by classification or deep learning alone.

---

## 📊 Part 1 — Customer Segmentation (RFM + K-Means)

Grouped 4,338 e-commerce customers into actionable business segments using **RFM analysis** and **K-Means clustering**.

### How it works

1. **Clean** 541,909 raw transactions (remove cancellations, null customers, invalid quantities)
2. **Build RFM table** — score each customer on Recency (days since last purchase), Frequency (number of orders), and Monetary value (total spend)
3. **Log-transform + standardize** — RFM values are heavily skewed (a few customers spend 100x the median), so we log-transform to reduce skew and scale so all three features carry equal weight in distance calculations
4. **Choose k** via the elbow method and silhouette score
5. **Profile and name segments** — translate cluster numbers into business labels

### Results

| Segment | Recency (days) | Frequency (orders) | Monetary (£) | Count |
|---------|---------------|-------------------|-------------|-------|
| **Champions** | 12 | 13.7 | £8,074 | 716 |
| **New Customers** | 18 | 2.1 | £552 | 837 |
| **At-Risk** | 71 | 4.1 | £1,803 | 1,173 |
| **Churned** | 183 | 1.3 | £344 | 1,612 |

**Business value:** Champions get loyalty rewards, At-Risk customers get re-engagement campaigns, Churned customers get win-back offers, New customers get onboarding nurture sequences.

**Skills demonstrated:** unsupervised learning, feature engineering on transactional data, handling skewed distributions, model selection without labels (silhouette score), translating clusters into business insight.

**Dataset:** [Online Retail — E-Commerce Data (Kaggle)](https://www.kaggle.com/datasets/carrie1/ecommerce-data) — 541,909 transactions from a UK retailer, 2010–2011.

---

## 🗣️ Part 2 — Review Sentiment Analysis (TF-IDF + Logistic Regression)

Built an NLP pipeline that classifies movie reviews as **positive or negative** from raw text.

### How it works

1. **Clean text** — strip HTML tags (`<br />`), remove punctuation and numbers, lowercase
2. **TF-IDF vectorization** — convert each review into a vector of 10,000 numbers, where each number represents how important a word (or bigram) is to *that* review versus the whole dataset. Common words like "the" get low scores; distinctive words like "brilliant" or "awful" get high scores
3. **Train Logistic Regression** on the sparse TF-IDF matrix
4. **Evaluate** on 10,000 held-out reviews
5. **Interpret** — inspect which words the model considers most positive and negative

### Results

| Metric | Score |
|--------|-------|
| **Accuracy** | **89.7%** |
| **ROC-AUC** | **0.961** |
| **F1-score (positive)** | 0.90 |
| **F1-score (negative)** | 0.90 |

**Top positive words:** excellent, great, best, loved, amazing
**Top negative words:** worst, awful, boring, waste, bad

The model's top words match human intuition perfectly — confirming it learned real sentiment patterns, not noise.

**Skills demonstrated:** text preprocessing, TF-IDF (document-term matrices), classification on sparse high-dimensional features, evaluation beyond accuracy (precision/recall/F1, ROC-AUC), model interpretability via coefficients.

**Dataset:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) — 50,000 reviews, balanced 25K positive / 25K negative.

---

## 🛠️ Tech Stack

Python, pandas, NumPy, scikit-learn (KMeans, TfidfVectorizer, LogisticRegression, silhouette_score), matplotlib, seaborn

---

## 📁 Repository Structure

```
ecommerce-ml/
├── README.md
├── customer_segmentation.ipynb    # RFM + K-Means clustering
├── review_sentiment.ipynb         # TF-IDF + Logistic Regression (NLP)
├── ecommerce_data.csv             # Online Retail transactions
└── imdb_reviews.csv               # IMDB movie reviews
```

---

## ⚙️ How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Place the two CSV files in the same folder as the notebooks and run each top to bottom. No external downloads needed — all data is included in the repository.

---

*ML portfolio — unsupervised learning + natural language processing.*
