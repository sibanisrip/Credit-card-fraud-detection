# Credit Card Fraud Detection using Machine Learning

A fraud detection system for the banking sector that identifies fraudulent credit card transactions from transaction history. The project tackles a very imbalanced dataset (0.17% fraud), compares five classifiers on the same held-out test set, combines the strongest two (Random Forest and XGBoost) into a soft-voting fusion model, and serves the result through an interactive Streamlit app.

**Live demo:** https://credit-card-fraud-detection-sibani-sri-perni.streamlit.app/

## Table of Contents

1. [Overview](#overview)
2. [Objectives](#objectives)
3. [Key Features](#key-features)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [System Architecture](#system-architecture)
7. [Algorithms and Techniques](#algorithms-and-techniques)
8. [Training, Validation and Testing](#training-validation-and-testing)
9. [Hyperparameter Tuning and Cross-Validation](#hyperparameter-tuning-and-cross-validation)
10. [Key Performance Metrics](#key-performance-metrics)
11. [Results](#results)
12. [Streamlit Application](#streamlit-application)
13. [Getting Started](#getting-started)
14. [Usage Examples](#usage-examples)
15. [Technology Stack](#technology-stack)
16. [Repository Structure](#repository-structure)
17. [Configuration](#configuration)
18. [Troubleshooting](#troubleshooting)
19. [Ethical Considerations](#ethical-considerations)
20. [Security Notes](#security-notes)
21. [Limitations and Future Improvements](#limitations-and-future-improvements)
22. [Conclusion](#conclusion)
23. [Contribution](#contribution)
24. [Author, Acknowledgments and Status](#author-acknowledgments-and-status)

---

## Overview

This project focuses on developing a robust fraud detection model for the banking sector, addressing ethical challenges and the technical difficulty of imbalanced datasets. The goal is to create an efficient approach to identify fraudulent transactions using consumers' transaction history.

Fraud is rare but costly, and a fraud model has to catch real fraud without flooding customers and analysts with false alarms. The project builds and evaluates such a model, compares five classifiers on the same held-out test set, combines the strongest two into a soft-voting fusion model, and reports honestly where the fusion helps and where it does not.

## Objectives

- Develop a predictive model that can effectively identify fraudulent transactions.
- Address the issue of imbalanced datasets to ensure the model's accuracy and reliability.
- Compare and analyze various machine learning algorithms to select the best-performing models.
- Employ a fusion method to combine top-performing classifiers based on key performance metrics.
- Provide a simple application so that anyone can score transactions.

## Key Features

**Modeling**
- Imbalance handling with SMOTE, applied to the training split only so that the test set stays realistic.
- Comparison of five classifiers: Logistic Regression, SGDClassifier, Gaussian Naive Bayes, XGBoost and Random Forest.
- Fusion model: Random Forest and XGBoost combined by soft voting (the average of their fraud probabilities).
- Hyperparameter tuning with grid search, randomized search, k-fold cross-validation and validation curves.
- Evaluation with accuracy, precision, recall, F1-score and ROC-AUC, including a train versus test comparison.

**Application**
- Upload a CSV of transactions (same columns as the Kaggle `creditcard.csv`) or load a built-in demo sample of 350 transactions.
- A fraud probability and a FRAUD / Legitimate label for every transaction.
- Summary metrics, charts of the predictions and of the probability distribution, and a table of flagged transactions.
- An adjustable decision threshold to trade missed fraud against false alarms.
- Ground-truth comparison when the uploaded file contains a `Class` column.

## Dataset

Kaggle, "Credit Card Fraud Detection" (mlg-ulb/creditcardfraud): 284,807 transactions made by European cardholders, of which 492 are fraud (0.17%). The CSV is not stored in this repository because of its size.

| Column | Description |
|---|---|
| `Time` | Seconds since the first transaction (dropped before training) |
| `V1` to `V28` | Anonymized features (PCA components) |
| `Amount` | Transaction amount (standardized for the model) |
| `Class` | Target: 1 = fraud, 0 = legitimate |

## Methodology

1. **Data collection and preprocessing:** load the transaction data, check for missing values, drop `Time`, split 80/20 (`random_state=100`) into 227,845 training and 56,962 test transactions (96 fraud in the test set), and standardize `Amount` using statistics from the training set only.
2. **SMOTE application:** only 0.17% of the transactions are fraud. **SMOTE (Synthetic Minority Over-sampling Technique)** balances the data by creating synthetic examples of the minority class (fraudulent transactions), so that the models are trained on a balanced dataset (227,449 legitimate and 227,449 fraud rows). It is applied to the **training split only**; the test set is left untouched so the results stay realistic.
3. **Model training and evaluation:** train the five models, tune them (grid or randomized search, validation curves) and evaluate each on the untouched test set with the key metrics.
4. **Fusion approach:** combine the top-performing models, Random Forest and XGBoost, by soft voting to create the fusion model.
5. **Performance comparison:** compare the individual models against the fusion model on the same test set.
6. **Final model for deployment:** the same fusion with the Random Forest depth capped at 14, so the saved model is about 5 MB instead of hundreds of MB. It trains in minutes with fixed settings and is the model used by the application.
7. **Ethical considerations:** discuss the implications of automated fraud detection in the financial sector (see [Ethical Considerations](#ethical-considerations)).

## System Architecture

**Training pipeline (notebook)**

```
┌──────────────────────────────────────────────────────────────┐
│     Kaggle dataset: 284,807 transactions (492 fraud)         │
└─────────────────┬────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────────┐
│  Preprocessing: drop Time → 80/20 split (seed 100)           │
│  → scale Amount (fit on the training split only)             │
└─────────────────┬────────────────────────────────────────────┘
                  │  train: 227,845 rows      test: 56,962 rows
                  ▼
┌──────────────────────────────────────────────────────────────┐
│  SMOTE on the training split only → 454,898 balanced rows    │
└─────────────────┬────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────────┐
│  Five models tuned with k-fold cross-validation              │
│  → Random Forest + XGBoost combined by soft voting (fusion)  │
└─────────────────┬────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────────┐
│  Evaluation on the untouched test set                        │
│  → save model/fraud_model.joblib                             │
└──────────────────────────────────────────────────────────────┘
```

**Prediction flow (Streamlit application)**

```
 CSV of transactions
        │
        ▼
 Scale Amount (saved mean and scale)
        │
   ┌────┴─────┐
   ▼          ▼
Random      XGBoost
Forest      (portable JSON)
   │          │
   └────┬─────┘
        ▼
 Average of the two fraud probabilities (soft voting)
        │
        ▼
 Probability ≥ threshold (default 0.50) → FRAUD / Legitimate
        │
        ▼
 Metrics, charts and a table of flagged transactions
```

## Algorithms and Techniques

- Logistic Regression
- XGBoost
- Random Forest Classifier
- Gaussian Naive Bayes (NB)
- Stochastic Gradient Descent Classifier (SGDClassifier)
- Fusion Model (a combination of the best-performing classifiers): Random Forest and XGBoost, combined by soft voting
- SMOTE for class imbalance

## Training, Validation and Testing

The data is used in three separate roles, so that every reported number is honest:

| Set | Size | Used for |
|---|---|---|
| **Training set** (after SMOTE) | 454,898 rows (227,449 legitimate, 227,449 fraud) | Fitting the models. Before SMOTE it had 227,845 rows, of which only 396 were fraud |
| **Validation** (inside the training set) | Folds of the SMOTE training set | Choosing hyperparameters with cross-validation. Never touches the test set |
| **Test set** | 56,962 rows (56,866 legitimate, 96 fraud), original class ratio, **no SMOTE** | The final, untouched evaluation. All results in the Results section come from here |

**Training versus test results.** The Random Forest, XGBoost and fusion models score about 1.00 on the training set because they fit the (partly synthetic) training data almost perfectly; the test set shows how they really perform:

| Model | Train accuracy | Train recall | Test accuracy | Test recall |
|---|---|---|---|---|
| Logistic Regression | 0.9843 | 0.97 | 0.9931 | 0.83 |
| SGDClassifier | 0.9834 | 0.97 | 0.9940 | 0.82 |
| Gaussian Naive Bayes | 0.9348 | 0.89 | 0.9769 | 0.83 |
| XGBoost | 0.99999 | 1.00 | 0.9987 | 0.79 |
| Random Forest | 1.0000 | 1.00 | 0.9989 | 0.80 |
| Fusion (first version) | 0.99999 | 1.00 | 0.9989 | 0.79 |

Train accuracy and test accuracy are not directly comparable: the training set is balanced 50/50 while the test set is 99.83% legitimate. This is why precision, recall and F1 on the fraud class are used for the final comparison.

## Hyperparameter Tuning and Cross-Validation

**k-fold cross-validation** splits the training data into *k* parts. The model is trained on *k - 1* parts and validated on the remaining one, rotating until every part has been the validation part once; the scores are then averaged. It gives a more reliable estimate than a single split and is how hyperparameters were compared, using ROC-AUC as the score.

| Model | Method | Folds | What was searched | Outcome |
|---|---|---|---|---|
| Logistic Regression | GridSearchCV | 2 (shuffled KFold) | `C` in 0.01, 0.1, 1, 10, 100, 1000 (12 fits) | Best CV AUC 0.998 at `C = 1000`; the final model was fitted with `C = 0.1` |
| XGBoost | GridSearchCV | 3 | `learning_rate` {0.2, 0.6} x `subsample` {0.3, 0.6, 0.9}, with depth 2 and 200 trees (18 fits) | Best: learning rate 0.6, subsample 0.9. These values were not applied to the final model (see notes below) |
| Gaussian Naive Bayes | `cross_val_score` | 5 | Nothing to tune | CV AUC 0.981 to 0.982 across the 5 folds |
| SGDClassifier | GridSearchCV | 2 | `alpha` (5 values) x `penalty` (3) x `max_iter` (3), logistic loss: 45 candidates, 90 fits | Best parameters taken from the search |
| Random Forest | RandomizedSearchCV | 2 | `max_depth` None or 5, 100 trees (2 candidates, 4 fits, about 13 minutes) | Unlimited depth chosen |

**Validation curves** were also plotted for Logistic Regression (`C`), XGBoost (learning rate), Random Forest (`n_estimators`, `max_depth`), SGD (`alpha`, `max_iter`) and Naive Bayes. Each curve compares training AUC with validation AUC as one hyperparameter changes, to spot overfitting.

**Two notes on the experiments**

- The cross-validation folds were taken from the SMOTE-balanced training data, so synthetic samples built from the same fraud cases can appear in both the training and validation parts of a fold. The cross-validation AUC values (for example 0.998) are therefore optimistic. The test set, which SMOTE never touched, is the trustworthy number.
- In the original experiments the tuned XGBoost values were passed to `XGBClassifier` as `params=...`, which XGBoost ignores, so the XGBoost model in the results (and inside the fusion model) runs on default settings. The final deployed model does the same on purpose and says so in the notebook.

## Key Performance Metrics

Accuracy, F1-score, Area Under the Curve (AUC), Precision and Recall. On a dataset this imbalanced, accuracy alone is misleading (predicting "legitimate" every time already scores 99.83%), so precision, recall and F1 on the fraud class are the metrics that matter most.

- **Confusion matrix:** the four counts of true negatives, false positives (legitimate transactions flagged as fraud), false negatives (missed fraud) and true positives (caught fraud).
- **Precision** = TP / (TP + FP): of the transactions flagged as fraud, how many really were. Low precision means many false alarms.
- **Recall (sensitivity)** = TP / (TP + FN): of the real frauds, how many were caught. Low recall means missed fraud.
- **F1-score:** the harmonic mean of precision and recall, one number that is low if either is low.
- **Accuracy:** the share of all predictions that were correct. Misleading here, because 99.83% of transactions are legitimate.
- **ROC curve and AUC:** the ROC curve plots the true-positive rate against the false-positive rate as the decision threshold moves. AUC is the area under it: 1.0 is perfect ranking, 0.5 is random. It shows how well a model ranks fraud above legitimate transactions, independent of any single threshold.
- **Threshold:** the probability above which a transaction is flagged (0.50 by default; adjustable in the application). Lowering it catches more fraud but adds false alarms.

## Results

All numbers are for the held-out test set: 56,962 transactions, 96 of them fraud.

| Model | Accuracy | Precision (fraud) | Recall (fraud) | F1 (fraud) | ROC-AUC | False positives | Missed fraud |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9931 | 0.18 | 0.83 | 0.29 | 0.98 | 377 | 16 |
| SGDClassifier | 0.9940 | 0.20 | 0.82 | 0.32 | 0.97 | 326 | 17 |
| Gaussian Naive Bayes | 0.9769 | 0.06 | 0.83 | 0.11 | 0.95 | 1,300 | 16 |
| XGBoost | 0.9987 | 0.58 | 0.79 | 0.67 | 0.97 | 54 | 20 |
| Random Forest (tuned, unlimited depth) | 0.9989 | 0.63 | 0.80 | 0.70 | 0.98 | 46 | 19 |
| Fusion, first version (RF + XGBoost, unlimited depth) | 0.9989 | 0.63 | 0.79 | 0.70 | 0.98 | 45 | 20 |
| **Deployed fusion (RF depth 14 + XGBoost)** | 0.9988 | 0.61 | 0.81 | 0.70 | 0.98 | 49 | 18 |

ROC-AUC values are read from the ROC curves in the notebook (test set, rounded to 2 decimals); the deployed fusion model's exact value is **0.982**. It catches 78 of the 96 fraud cases, at about 15 ms per transaction on a single CPU thread.

**What the results show**

- Compared with Logistic Regression, SGDClassifier and Gaussian Naive Bayes, the fusion model keeps recall at about 0.8 while cutting false positives by **87.0%, 85.0% and 96.2%** (377, 326 and 1,300 down to 49).
- The fusion model performs **on par with the tuned Random Forest and XGBoost** (precision 0.61 to 0.63, F1 0.70). It does not clearly beat the best single model: with only 96 fraud cases in the test set, a difference of one or two cases is not meaningful. Its value is that it combines two strong models into one stable, deployable model.
- Accuracy is a poor guide on this dataset, because predicting "legitimate" for everything already scores 99.83%. Precision, recall and F1 on the fraud class are the metrics that matter.

**Effect of the decision threshold** (deployed fusion model, full test set):

| Threshold | Flagged | Fraud caught | Missed | False positives | Precision | Recall |
|---|---|---|---|---|---|---|
| 0.20 | 256 | 80 | 16 | 176 | 0.31 | 0.83 |
| 0.35 | 171 | 79 | 17 | 92 | 0.46 | 0.82 |
| **0.50 (default)** | 127 | 78 | 18 | 49 | 0.61 | 0.81 |
| 0.70 | 103 | 75 | 21 | 28 | 0.73 | 0.78 |
| 0.90 | 84 | 72 | 24 | 12 | 0.86 | 0.75 |

Lower thresholds catch more fraud but raise false alarms; higher thresholds do the reverse.

## Streamlit Application

The application loads the saved model, scores an uploaded CSV of transactions (same columns as the Kaggle file), and shows how many were flagged, charts of the predictions and fraud probabilities, and a table of flagged transactions sorted by fraud probability. A slider sets the fraud-probability threshold (default 0.50, range 0.05 to 0.95).

A demo sample of 350 transactions (50 fraud, 300 legitimate) is included; the model flags 48 of the 50 frauds and none of the 300 legitimate rows. The demo rows are drawn from the full dataset, so some may also have been used in training; the test-set results above are the real performance measure.

## Getting Started

**Prerequisites:** Python 3.12 (the version used for the live application) and Git.

```bash
# 1. Clone the repository
git clone https://github.com/sibanisrip/Credit-card-fraud-detection.git
cd Credit-card-fraud-detection

# 2. Create a virtual environment
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
python -m streamlit run app.py
```

The application opens at http://localhost:8501. Click **Or load the demo sample** to try it straight away.

> The model was saved with **scikit-learn 1.6.1**. Keep the versions pinned in `requirements.txt`, otherwise the model may not load.

**Retraining the model (optional)**

1. Download the dataset from Kaggle (`mlg-ulb/creditcardfraud`) and place `creditcard.csv` next to the notebook.
2. Open `finalmini_project_updated.ipynb` (Google Colab works well) and run all cells. The slow comparison cells are skipped by default (`RUN_SLOW = False`); the final cells train the deployed model in minutes, save `model/fraud_model.joblib` and `sample_transactions.csv`, and write `app.py`.

## Usage Examples

**Example 1: Try the demo sample.** Open the application and click **Or load the demo sample**. The 350 transactions are scored: 48 are flagged, catching 48 of the 50 real frauds with none of the 300 legitimate rows flagged.

**Example 2: Score your own transactions.** Upload a CSV with the columns `V1` to `V28` and `Amount` (`Time` and `Class` are optional). The application adds two columns, `fraud_probability` and `prediction` (`FRAUD` or `Legitimate`), and lists the flagged rows.

**Example 3: Adjust the threshold.** Use the slider to change the probability above which a transaction is flagged. The table in the [Results](#results) section shows the effect on the full test set.

**Example 4: Score transactions from Python.**

```python
import joblib, pandas as pd, xgboost as xgb

bundle = joblib.load("model/fraud_model.joblib")
booster = xgb.Booster()
booster.load_model(bytearray(bundle["xgb_json"]))

data = pd.read_csv("sample_transactions.csv")
X = data[bundle["features"]].copy()
X["Amount"] = (X["Amount"] - bundle["amount_mean"]) / bundle["amount_scale"]

# Soft voting: average of the two models' fraud probabilities
proba = (bundle["rf"].predict_proba(X)[:, 1] + booster.predict(xgb.DMatrix(X))) / 2
print("Flagged as fraud:", int((proba >= 0.5).sum()))
```

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| Language | Python 3.12 | Core application |
| UI framework | Streamlit 1.68.0 | Web application |
| Machine learning | scikit-learn 1.6.1 | Random Forest, Logistic Regression, SGD, Naive Bayes, tuning and metrics |
| Gradient boosting | XGBoost (`xgboost-cpu` 3.4.1) | XGBoost classifier |
| Imbalance handling | imbalanced-learn | SMOTE (notebook only) |
| Data processing | pandas 3.1.2, NumPy 2.5.5 | Data manipulation |
| Model storage | joblib 1.6.0 | Saving and loading the model |
| Visualization | matplotlib, seaborn, Streamlit charts | Notebook plots and application charts |
| Notebook environment | Jupyter / Google Colab | Experiments and retraining |
| Deployment | Streamlit Community Cloud | Live demo |

## Repository Structure

```
Credit-card-fraud-detection/
│
├── finalmini_project-.ipynb           # Original experiment notebook (slow, kept for reference)
├── finalmini_project_updated.ipynb    # Same notebook + fast final training + application code
├── app.py                             # Streamlit application
├── requirements.txt                   # Pinned Python dependencies
├── sample_transactions.csv            # 350 demo transactions (50 fraud, 300 legitimate)
├── README.md                          # This file
│
└── model/
    └── fraud_model.joblib             # Trained Random Forest + XGBoost (portable JSON) + scaling values
```

| File | Description |
|---|---|
| `finalmini_project-.ipynb` | The original experiment notebook: data exploration, SMOTE, the five models, hyperparameter searches and the first fusion model. Takes many hours to run end to end |
| `finalmini_project_updated.ipynb` | The same notebook plus a fast final training step that saves the model and writes `app.py`. The slow comparison cells are skipped by default (`RUN_SLOW = False`) and their saved outputs stay visible |
| `app.py` | The Streamlit application (identical to the one written by the updated notebook) |
| `model/fraud_model.joblib` | The trained Random Forest and XGBoost (XGBoost stored in its portable JSON format), the feature names and the Amount scaling values |
| `sample_transactions.csv` | 350 demo transactions drawn from the Kaggle dataset |
| `requirements.txt` | Libraries needed to run the application |

## Configuration

There are no API keys or environment variables. Everything the application needs is in the repository:

| Setting | Where | Default |
|---|---|---|
| Model file | `model/fraud_model.joblib` (also looked up next to `app.py`) | Included |
| Demo data | `sample_transactions.csv` | Included |
| Fraud threshold | Slider in the application | 0.50 (range 0.05 to 0.95) |
| Python and library versions | `requirements.txt` | Pinned |

## Troubleshooting

**The model file cannot be loaded, or a version warning appears.** The model was saved with scikit-learn 1.6.1. Install the pinned versions with `pip install -r requirements.txt`, and check what you have with `python -c "import sklearn, xgboost; print(sklearn.__version__, xgboost.__version__)"`.

**`No module named 'streamlit'` (or another module).** Run `pip install -r requirements.txt` inside the activated virtual environment.

**`Missing columns: [...]` in the application.** The CSV must contain `V1` to `V28` and `Amount`, with the same names as the Kaggle `creditcard.csv`.

**`streamlit` is not recognized (Windows).** Run it through Python: `python -m streamlit run app.py`.

**Deploying on Streamlit Community Cloud.** Choose Python 3.12 in the advanced settings before deploying (it cannot be changed afterwards without redeploying), and keep `requirements.txt` in the repository root. Do not put a Python version line inside `requirements.txt`.

## Ethical Considerations

- **False positives have a human cost.** At precision 0.61, about four in ten flagged transactions are legitimate. Blocking them automatically would inconvenience customers, so flagged transactions are best treated as candidates for review, with the threshold chosen to balance missed fraud against false alarms.
- **Missed fraud has a cost too.** The model misses 18 of 96 fraud cases at the default threshold; it should support fraud analysts, not replace them.
- **Privacy:** the dataset is anonymized (PCA-transformed features), and no personal data is used or stored.
- **Limits of the data:** it covers two days of transactions from European cardholders in 2013. Fraud patterns change over time, so a real deployment would need monitoring and regular retraining, and the results here should not be assumed to hold for other banks or periods.

## Security Notes

- The application does not store anything: uploaded files are processed in memory and are not saved.
- Do not upload real cardholder data to a public demo.
- The model file is a pickle (joblib). Only load model files from sources you trust.

## Limitations and Future Improvements

**Known limitations**
- Cross-validation was run on SMOTE-balanced data, so cross-validation scores are optimistic (see the notes in the tuning section).
- The XGBoost model uses default settings; the tuned parameters were not applied.
- The test set contains only 96 fraud cases, so small differences between models are not statistically meaningful.
- The data is limited to two days of 2013 transactions from European cardholders.

**Planned improvements**
- [ ] Apply SMOTE inside each cross-validation fold (imbalanced-learn pipeline) so validation scores are not optimistic.
- [ ] Apply the tuned XGBoost parameters properly and re-evaluate the fusion model.
- [ ] Choose the threshold from the real cost of a false alarm versus a missed fraud.
- [ ] Add probability calibration and SHAP explanations for flagged transactions.
- [ ] Test on more recent data and monitor drift.
- [ ] Add a Docker image and a Hugging Face Space.

## Conclusion

The project builds a fraud detector that handles heavy class imbalance with SMOTE, compares five algorithms on the same test set, and combines the two strongest into a fusion model that matches the best single models while cutting false positives by 85 to 96% compared with the linear and Naive Bayes baselines. A Streamlit application and a small, reproducible saved model make it easy to try.

## Contribution

- Demonstrates a fusion-based model for fraud detection and measures honestly what it adds.
- Provides a thorough comparison of five algorithms on the same imbalanced test set.
- Handles imbalance correctly by applying SMOTE to the training split only.
- Delivers a deployable model and application, with a fast, reproducible final training step.
- Discusses the ethical trade-offs of automated fraud detection.

## Author, Acknowledgments and Status

**Author:** Sibani Sri Perni

**Acknowledgments**
- [Kaggle / ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) for the Credit Card Fraud Detection dataset.
- [scikit-learn](https://scikit-learn.org), [XGBoost](https://xgboost.readthedocs.io) and [imbalanced-learn](https://imbalanced-learn.org) for the modeling tools.
- [Streamlit](https://streamlit.io) for the web framework and Community Cloud hosting.

**Status:** Complete and deployed on Streamlit Community Cloud. Last updated: December 2026.
