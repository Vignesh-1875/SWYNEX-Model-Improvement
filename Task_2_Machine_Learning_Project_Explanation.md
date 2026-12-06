# Titanic Survival Prediction Using Machine Learning

**Internship:** SWYNEX Technologies  
**Task:** Task 2 – Machine Learning Model  
**Dataset:** Titanic Passenger Dataset  
**Project:** Titanic Survival Prediction Using Machine Learning

## 1. Project Introduction

The objective of this project is to build and compare machine-learning classifiers that predict whether a Titanic passenger survived. This is a **binary classification** problem: each passenger is assigned one of two labels:

- `0` — did not survive
- `1` — survived

The project compares Logistic Regression with a Random Forest Classifier. Both models learn patterns from passenger information, then predict survival for passengers held out from training. The implementation and notebook are in [`SWYNEX-Machine-Learning-Model/Programming/train_models.py`](SWYNEX-Machine-Learning-Model/Programming/train_models.py) and [`SWYNEX-Machine-Learning-Model/Machine_Learning_Model.ipynb`](SWYNEX-Machine-Learning-Model/Machine_Learning_Model.ipynb).

## 2. Dataset Description

The supplied CSV contains **891 passenger records** and **12 source columns**. The target column is `Survived`. The observed target distribution is:

| Target value | Meaning | Passengers |
|---:|---|---:|
| 0 | Did not survive | 549 |
| 1 | Survived | 342 |

### Input features

The model uses nine input features. Two are engineered from the original dataset:

| Feature | Description |
|---|---|
| `Pclass` | Passenger ticket class |
| `Sex` | Passenger sex |
| `Age` | Passenger age |
| `SibSp` | Number of siblings or spouses aboard |
| `Parch` | Number of parents or children aboard |
| `Fare` | Passenger fare |
| `Embarked` | Port of embarkation |
| `FamilySize` | `SibSp + Parch + 1`, including the passenger |
| `CabinKnown` | `1` if a cabin value is recorded, otherwise `0` |

`Survived` is the target, not an input. Identifier and text fields such as `PassengerId`, `Name`, and `Ticket` are not included as model features. The raw `Cabin` value is also not used directly; only the derived `CabinKnown` indicator is used.

## 3. Data Preprocessing

Preprocessing is implemented with scikit-learn `Pipeline` and `ColumnTransformer` components. Each model gets its own preprocessing pipeline, and each pipeline is fitted on training data only.

### Missing values

- Missing numerical values are filled with the **median** calculated from the training subset.
- Missing categorical values are filled with the **most frequent** training-subset category.
- In the supplied data, `Age` has 177 missing values, `Embarked` has 2, and `Cabin` has 687. The engineered `CabinKnown` feature records whether a cabin value is present; it does not impute the cabin itself.

### Categorical encoding

`Sex` and `Embarked` are transformed using **one-hot encoding** into binary indicator columns. The encoder uses `handle_unknown="ignore"`, so a category not encountered during training does not cause a prediction-time failure.

### Feature scaling and preparation

The numerical features (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `FamilySize`, and `CabinKnown`) are standardized with `StandardScaler`. Scaling centers each feature around its training mean and scales it by its training standard deviation. This is useful for Logistic Regression, where differences in feature scale can affect model fitting.

The same preprocessing sequence is applied in both model pipelines for consistency, including scaling before Random Forest. The Random Forest itself does not generally require scaled inputs, but scaling is part of the shared implementation here.

Keeping imputation, encoding, and scaling inside the pipelines prevents **data leakage**: preprocessing statistics and category mappings are learned from training data rather than from the held-out test data.

## 4. Machine Learning Algorithms

### Logistic Regression

Despite its name, Logistic Regression is a classification algorithm. It combines the input features using learned weights, then applies a logistic function to estimate the probability of survival. The default decision threshold assigns a passenger to the survival class when the estimated probability is at least 0.5.

It is a relatively simple, efficient model and provides a useful baseline. Its decision boundary is linear in the transformed feature space, so it may not capture every complex interaction or non-linear pattern. This implementation uses `max_iter=1000` and `random_state=42`.

### Random Forest Classifier

A Random Forest trains multiple decision trees using varied samples and feature selections. Each tree makes a prediction, and the forest combines their outputs to produce a class prediction and survival probability.

The collection of trees can represent non-linear relationships and feature interactions without requiring them to be specified explicitly. Compared with Logistic Regression, a forest is generally less straightforward to interpret. This implementation uses scikit-learn's `RandomForestClassifier` with `random_state=42`.

## 5. Model Training

The data is divided into training and testing subsets using an **80:20 split**:

- **Training:** 712 passengers (80%)
- **Testing:** 179 passengers (20%)

The split uses `random_state=42` for reproducibility and `stratify=target` to preserve approximately the same survived/not-survived proportions in both subsets.

Each pipeline is fitted using only the training features and labels. After fitting, `predict` produces test-set class labels, while `predict_proba` produces survival probabilities. The latter are used to calculate ROC-AUC and draw ROC curves. The test subset is held out for evaluation; it is not used to fit either model or its preprocessing transformations.

## 6. Model Evaluation

The reported metrics are calculated from test-set predictions. Precision, recall, and F1-score refer to the positive class (`Survived = 1`).

- **Accuracy:** fraction of all test predictions that are correct.
- **Precision:** among passengers predicted to have survived, the fraction who actually survived.
- **Recall:** among passengers who actually survived, the fraction correctly identified as survivors.
- **F1-score:** harmonic mean of precision and recall, balancing the two.
- **Confusion matrix:** counts correct and incorrect predictions for each actual and predicted class.
- **ROC-AUC:** measures how well predicted probabilities rank survivors above non-survivors across possible thresholds. A value closer to 1 indicates better separation; 0.5 is the random-ranking reference.

## 7. Model Comparison

The following values are from the saved test-set results in [`model_comparison.csv`](SWYNEX-Machine-Learning-Model/results/model_comparison.csv); no scores have been estimated or regenerated for this explanation.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.810056 | 0.777778 | 0.710145 | 0.742424 | 0.840711 |
| Random Forest | 0.798883 | 0.761905 | 0.695652 | 0.727273 | 0.826614 |

**Logistic Regression performed better on this particular held-out split**: it has higher values for all five reported metrics. Its accuracy is approximately 81.0%, compared with approximately 79.9% for Random Forest. The difference in accuracy is modest, and the result should be understood as a comparison on this dataset, feature set, split, and model configuration—not proof that Logistic Regression is always superior.

One reasonable interpretation is that the patterns represented by these features are captured effectively by Logistic Regression on this split. Although Random Forest can represent more complex non-linear patterns, that flexibility did not translate into better test-set metrics in this run. The scores alone cannot establish the exact cause of the difference.

## 8. Results and Visualizations

### Confusion matrices

Rows are actual labels and columns are predicted labels. The class order is **Not Survived (0), Survived (1)**.

**Logistic Regression**

| Actual \ Predicted | Not Survived | Survived |
|---|---:|---:|
| Not Survived | 96 | 14 |
| Survived | 20 | 49 |

**Random Forest**

| Actual \ Predicted | Not Survived | Survived |
|---|---:|---:|
| Not Survived | 95 | 15 |
| Survived | 21 | 48 |

For example, Logistic Regression correctly classified 96 passengers who did not survive and 49 passengers who survived. It incorrectly predicted survival for 14 non-survivors and missed 20 actual survivors.

### Saved charts

**Confusion matrix heatmaps**

![Confusion matrices for Logistic Regression and Random Forest](SWYNEX-Machine-Learning-Model/results/confusion_matrix.png)

**Model accuracy comparison**

![Test accuracy comparison](SWYNEX-Machine-Learning-Model/results/model_comparison.png)

**ROC curves**

![ROC curves for both models](SWYNEX-Machine-Learning-Model/results/roc_curve.png)

The ROC plot shows both models above the random baseline; Logistic Regression has the higher AUC in this run (0.840711 versus 0.826614). The accuracy chart shows a small advantage for Logistic Regression, while the confusion matrices reveal the types and counts of classification errors.

## 9. Conclusion

This project prepared Titanic passenger features, handled missing data and categorical values through leakage-safe pipelines, trained Logistic Regression and Random Forest classifiers, and compared their predictions on a stratified 80:20 test split. In the saved results, Logistic Regression achieved the stronger scores across accuracy, precision, recall, F1-score, and ROC-AUC.

Key concepts demonstrated include:

- Separating model inputs from the target and creating useful derived features.
- Fitting preprocessing steps on training data to avoid leakage.
- Comparing classifiers with metrics that describe different aspects of performance.
- Interpreting confusion matrices and ROC curves alongside summary scores.

The same workflow can be applied to other classification problems by defining an appropriate target, preparing suitable input features, selecting relevant algorithms and evaluation metrics, and testing on data that was not used for fitting. A model's results should always be interpreted in the context of its dataset and evaluation setup.

## Project Artifacts

- Python implementation: [`train_models.py`](SWYNEX-Machine-Learning-Model/Programming/train_models.py)
- Notebook: [`Machine_Learning_Model.ipynb`](SWYNEX-Machine-Learning-Model/Machine_Learning_Model.ipynb)
- Dataset: [`titanic.csv`](SWYNEX-Machine-Learning-Model/data/titanic.csv)
- Metrics: [`model_comparison.csv`](SWYNEX-Machine-Learning-Model/results/model_comparison.csv)
