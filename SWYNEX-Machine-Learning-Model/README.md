# SWYNEX - Titanic Machine Learning Model

This project trains and compares two models that predict Titanic passenger survival. It builds on the Task 1 feature engineering (`FamilySize` and `CabinKnown`) and evaluates both classifiers on the same held-out test set.

## Objectives

- Prepare passenger features for classification without leaking test-set information.
- Train Logistic Regression and Random Forest classifiers.
- Compare both models using standard classification metrics and visualizations.
- Explain the results in a beginner-friendly way.

## Dataset

`data/titanic.csv` is the Titanic passenger dataset used in Task 1. It contains 891 passengers and 12 source columns, including `Survived` as the target. The input features used here are `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, `FamilySize`, and `CabinKnown`.

The notebook derives `FamilySize` and `CabinKnown` from the raw columns. Missing numeric values are filled with the training-set median, missing categories with the training-set most frequent value, and categorical features are one-hot encoded. Numeric features are standardized for Logistic Regression. All learned preprocessing is inside each model's scikit-learn Pipeline and is fit only on the training data.

## Algorithms

- **Logistic Regression**: a linear classifier that estimates the probability of survival. It is relatively fast and interpretable, but may not capture complex non-linear relationships.
- **Random Forest Classifier**: combines predictions from many decision trees. It can model non-linear patterns and feature interactions, but is generally less interpretable and can overfit if not controlled.

Both use a stratified 80/20 train-test split with `random_state=42`. The Random Forest uses `random_state=42`, and Logistic Regression uses `max_iter=1000` and `random_state=42`.

## Evaluation and Results

Precision, recall, and F1 are reported for the positive class (`Survived = 1`). ROC-AUC is calculated using predicted survival probabilities.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8101 | 0.7778 | 0.7101 | 0.7424 | 0.8407 |
| Random Forest | 0.7989 | 0.7619 | 0.6957 | 0.7273 | 0.8266 |

These are actual results from the included dataset and the fixed split. Logistic Regression scored higher on all five reported metrics in this run. Its F1 score is higher by about 0.015, and its ROC-AUC is higher by about 0.014. This does not mean Logistic Regression is always better: the result reflects this feature set, split, and model configuration. Random Forest can represent more complex patterns, while Logistic Regression is simpler and easier to explain. Based on the chosen selection rule (highest F1, ROC-AUC as a tie-breaker), Logistic Regression is selected.

The saved classification reports and confusion matrices provide class-level detail beyond the summary table. A confusion matrix counts correct and incorrect predictions; the ROC curve shows the trade-off between true-positive and false-positive rates as the classification threshold changes.

## Visualizations

- [Confusion matrix heatmaps](results/confusion_matrix.png)
- [Accuracy comparison](results/model_comparison.png)
- [ROC curves](results/roc_curve.png)
- [Numeric model comparison](results/model_comparison.csv)

## Project Structure

```text
SWYNEX-Machine-Learning-Model/
├── Programming/
│   └── train_models.py
├── Machine_Learning_Model.ipynb
├── data/
│   └── titanic.csv
├── results/
│   ├── model_comparison.csv
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── roc_curve.png
└── README.md
```

## Run the Project

From this directory, install the required packages if they are not already installed:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Run the end-to-end Python implementation:

```bash
python Programming/train_models.py
```

Or launch Jupyter and open `Machine_Learning_Model.ipynb`:

```bash
jupyter notebook Machine_Learning_Model.ipynb
```

Run the notebook cells from top to bottom. The comparison CSV and charts are written to `results/`.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, and Jupyter Notebook.
