# Breast Cancer Classification with Logistic Regression

Classify breast tumours as **malignant** or **benign** from 30 cell-nucleus measurements using logistic regression (scikit-learn), evaluated with a confusion matrix and a classification report.

> **Disclaimer:** This is a learning project, not a medical tool, and must not be used for diagnosis.

## Results

Held-out test set: 114 samples (20% split, `random_state=42`).

| Metric | Value |
|---|---|
| Accuracy | 95.6% |
| Malignant precision / recall | 0.97 / 0.91 |
| Benign precision / recall | 0.95 / 0.99 |
| Macro F1 | 0.95 |

Confusion matrix (rows = actual, columns = predicted):

|  | Predicted malignant | Predicted benign |
|---|---|---|
| **Actual malignant** | 39 | 4 |
| **Actual benign** | 1 | 70 |

4 of 43 malignant tumours were predicted benign (missed cancers); only 1 benign tumour was flagged malignant.

> **Note on labels:** In scikit-learn's breast cancer dataset, class `0` is **malignant** and class `1` is **benign**. The notebook's heatmap labels the axes the other way round (`['Benign', 'Malignant']`); the table above and `assets/confusion_matrix.png` use the correct order.

Adding `StandardScaler` (not in the notebook) raises test accuracy to 97.4% and malignant recall to 95.3%. 5-fold cross-validation gives 95.1% without scaling and 98.1% with it. These extra figures come from re-running the split and model, not from the notebook.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset, loaded with `sklearn.datasets.load_breast_cancer()`; no download is needed.

- 569 samples, 30 numeric features, no missing values
- Features: mean, standard error ("error") and worst value of 10 measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension)
- Target: 212 malignant (0) and 357 benign (1)

## Approach

1. Load the dataset and build a DataFrame; save it as `breast_cancer_data.csv`.
2. Inspect with `describe()`, `info()` and a missing-value check.
3. Split 80/20: 455 training and 114 test samples.
4. Train `LogisticRegression(max_iter=10000)`.
5. Predict and evaluate with accuracy, confusion matrix and classification report.
6. Plot the confusion matrix as a seaborn heatmap.

## Getting started

```bash
git clone https://github.com/<your-username>/breast-cancer-classification.git
cd breast-cancer-classification
pip install -r requirements.txt
jupyter notebook "Machine_learning4(Confusion_matrix).ipynb"
```

## Project structure

```
.
├── Machine_learning4(Confusion_matrix).ipynb
├── Project_Report.pdf
├── assets/confusion_matrix.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Limitations

- Features are not scaled, and only one random split is used.
- Missing cancers (false negatives) are the costly error here: recall for malignant is 91%.
- A single, well-known dataset; not validated on new hospital data.

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
