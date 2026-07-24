# Amazon Review Sentiment Analysis

A sentiment classifier trained on real Amazon product reviews, built with scikit-learn. Goes beyond raw accuracy to interpret *which words* drive the model's predictions, surfacing human-readable insight into what separates positive and negative reviews.

## Overview

- Trained on 5,000 real Amazon reviews (from the [Amazon Polarity dataset](https://huggingface.co/datasets/amazon_polarity))
- **78.8% accuracy** on held-out test data
- Uses TF-IDF vectorization + Logistic Regression — an interpretable, explainable approach (as opposed to a black-box model), so individual word contributions can be examined directly
- Surfaces the top words driving positive vs. negative predictions, visualized as a chart

## Tech Stack

- Python, pandas
- scikit-learn (TF-IDF, Logistic Regression)
- matplotlib / seaborn
- Jupyter Notebook

## Approach

1. **Data loading** — 5,000 real Amazon reviews, labeled positive/negative based on original star ratings
2. **Text cleaning** — lowercasing, punctuation removal, whitespace normalization
3. **Feature extraction** — TF-IDF vectorization (top 5,000 words, English stop words removed)
4. **Model training** — Logistic Regression, evaluated on an 80/20 train/test split
5. **Interpretation** — extracting and visualizing the model's learned word coefficients to identify the strongest positive/negative indicators

## Results

| Metric | Score |
|---|---|
| Accuracy | 78.8% |
| Precision (negative) | 0.76 |
| Precision (positive) | 0.83 |
| F1-score (macro avg) | 0.79 |

**Top positive indicators:** great, love, excellent, best, easy, good, amazing, awesome
**Top negative indicators:** bad, waste, disappointed, boring, worst, poor, terrible, horrible

The alignment between the model's learned weights and human intuition (e.g., "waste" and "disappointed" strongly predicting negative sentiment) suggests the model captured genuine sentiment signal rather than spurious correlations in the data.

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install jupyter pandas scikit-learn matplotlib seaborn nltk datasets
jupyter notebook
```

Open `sentiment_analysis.ipynb` and run all cells.

## Possible extensions

- Compare against other models (Naive Bayes, SVM, or a fine-tuned transformer)
- Expand to multi-class sentiment (e.g., 1-5 star prediction instead of binary)
- Build a small interface for live prediction on user-entered text
- Analyze sentiment by product category