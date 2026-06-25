<div align="center">

# 🌧️ Australian Rainfall Prediction

### Machine Learning Classification — Data Preprocessing · Model Tuning · Evaluation · Feature Analysis

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge" alt="Matplotlib"/>
</p>

<p>
  <img src="https://img.shields.io/badge/status-completed-00C896?style=flat-square" alt="Status completed"/>
  <img src="https://img.shields.io/badge/task-binary%20classification-blue?style=flat-square" alt="Binary classification"/>
  <img src="https://img.shields.io/badge/best%20accuracy-84.5%25-blueviolet?style=flat-square" alt="Best accuracy 84.5%"/>
</p>

</div>

---

## 📌 Overview

This project predicts whether it will rain in the Melbourne area using historical Australian weather observations.

The workflow cleans and prepares the data, engineers a seasonal feature, preprocesses numerical and categorical columns, tunes two classifiers with stratified cross-validation, and compares their performance using accuracy and rainy-day recall.

The two evaluated models are:

- **Random Forest Classifier**
- **Logistic Regression**

> This is a refactored portfolio implementation based on a guided IBM/Coursera Machine Learning project.

---

## 📊 Dataset Summary

| Metric | Value |
| --- | ---: |
| Total observations after preparation | 7,557 |
| Non-rainy observations (`No`) | 5,766 |
| Rainy observations (`Yes`) | 1,791 |
| Rainy-day proportion | 23.7% |
| Non-rainy baseline accuracy | 76.3% |
| Test-set size | 20% |
| Cross-validation | Stratified 5-fold |

The analysis focuses on three nearby locations:

| Location | Included |
| --- | :---: |
| Melbourne | ✅ |
| Melbourne Airport | ✅ |
| Watsonia | ✅ |

Because the target is imbalanced, model evaluation includes both overall accuracy and recall for the rainy-day (`Yes`) class.

---

## 🧠 Machine Learning Workflow

<table>
<tr>
<td width="50%" valign="top">

### 🧹 Data Preparation

- Remove rows containing missing values
- Restrict observations to the Melbourne area
- Convert the date column to a datetime value
- Engineer an Australian `Season` feature
- Preserve yesterday's rainfall as `RainYesterday`
- Use `RainToday` as the prediction target

</td>
<td width="50%" valign="top">

### ⚙️ Modeling

- Stratified train/test split
- Standard scaling for numerical features
- One-hot encoding for categorical features
- Reusable scikit-learn preprocessing pipeline
- Grid search with stratified cross-validation
- Accuracy and rainy-day recall evaluation

</td>
</tr>
</table>

---

## 🏆 Model Results

| Model | Test Accuracy | Recall — Rain (`Yes`) | Best CV Accuracy |
| --- | ---: | ---: | ---: |
| **Random Forest** | **84.5%** | 51.1% | **85.2%** |
| Logistic Regression | 83.0% | **51.4%** | 83.7% |

### Result Interpretation

- Random Forest achieved the highest test accuracy at **84.5%**.
- Logistic Regression achieved slightly higher recall for rainy days: **51.4%** compared with **51.1%**.
- Both models outperform the **76.3%** non-rainy baseline.
- Accuracy alone is insufficient because missed rainy days matter; recall for the `Yes` class provides important additional context.
- `Humidity3pm` was the most important Random Forest feature.

---

## 🎛️ Selected Hyperparameters

| Model | Parameter | Selected Value |
| --- | --- | --- |
| Random Forest | `n_estimators` | `100` |
| Random Forest | `max_depth` | `20` |
| Random Forest | `min_samples_split` | `2` |
| Logistic Regression | `solver` | `liblinear` |
| Logistic Regression | `penalty` | `l2` |
| Logistic Regression | `class_weight` | `None` |

The exact metrics and parameter selections are available in [`artifacts/metrics.json`](artifacts/metrics.json).

---

## 📈 Feature Importance

The chart below shows the 20 leading Random Forest features.

<div align="center">

<img src="artifacts/random_forest_feature_importance.png" alt="Random Forest feature importance" width="850"/>

</div>

The most important feature in this run was **`Humidity3pm`**.

---

## 🔍 Confusion Matrices

<table>
<tr>
<td width="50%" align="center">

### Random Forest

<img src="artifacts/random_forest_confusion_matrix.png" alt="Random Forest confusion matrix" width="430"/>

</td>
<td width="50%" align="center">

### Logistic Regression

<img src="artifacts/logistic_regression_confusion_matrix.png" alt="Logistic Regression confusion matrix" width="430"/>

</td>
</tr>
</table>

---

## 🧰 Tech Stack

| Category | Tools |
| --- | --- |
| Programming language | Python 3.13 |
| Data processing | Pandas |
| Machine learning | scikit-learn |
| Models | Random Forest, Logistic Regression |
| Model selection | GridSearchCV, StratifiedKFold |
| Visualization | Matplotlib, Seaborn |
| Testing | Python `unittest` |
| Version control | Git, GitHub |

---

## 📁 Project Structure

```text
australian-rainfall-prediction/
│
├── src/
│   └── train.py
│
├── tests/
│   └── test_train.py
│
├── artifacts/
│   ├── metrics.json
│   ├── random_forest_classification_report.json
│   ├── logistic_regression_classification_report.json
│   ├── random_forest_confusion_matrix.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_feature_importance.png
│   └── random_forest_feature_importance.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/malakmohamed172/australian-rainfall-prediction.git
cd australian-rainfall-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

#### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

#### macOS / Linux

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

---

## ▶️ How to Run

Run the complete training and evaluation workflow:

```bash
python src/train.py
```

The script downloads the IBM-hosted dataset and saves the generated reports, tables, and plots under:

```text
artifacts/
```

To use a local CSV file or a different output directory:

```bash
python src/train.py --data path/to/weatherAUS-2.csv --output-dir results
```

---

## 🧪 Run Tests

```bash
python -m unittest discover -s tests
```

---

## 📦 Generated Outputs

| Output | Description |
| --- | --- |
| `metrics.json` | Dataset summary, accuracy, recall, CV scores, and best parameters |
| Classification report JSON files | Precision, recall, F1-score, and support |
| Confusion matrix PNG files | Correct and incorrect predictions by class |
| Feature-importance PNG | Visual ranking of the 20 leading features |
| Feature-importance CSV | Full tabular Random Forest importance ranking |

---

## 🔮 Future Improvements

- Compare gradient boosting models such as XGBoost or LightGBM
- Tune classification thresholds for higher rainy-day recall
- Evaluate precision-recall and ROC curves
- Add time-aware validation to reflect chronological forecasting
- Investigate imputation instead of dropping every incomplete row
- Package the trained model behind a small prediction API or web interface

---

## 👩‍💻 Author

**Malak Mohamed Hussein**

Software Engineering student interested in Machine Learning, Computer Vision, Data Analysis, and Full-Stack Development.

---

## ⭐ Project Status

| Component | Status |
| --- | --- |
| Data preparation | ✅ Completed |
| Feature engineering | ✅ Completed |
| Random Forest training | ✅ Completed |
| Logistic Regression training | ✅ Completed |
| Cross-validation and tuning | ✅ Completed |
| Model evaluation | ✅ Completed |
| Result visualizations | ✅ Completed |
| Automated test | ✅ Completed |
| GitHub documentation | ✅ Completed |

<div align="center">

⭐ **If you find this project useful, consider giving it a star!** ⭐

</div>
