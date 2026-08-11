# 🍷 K-Nearest Neighbors (KNN) — Wine Classification

A **K-Nearest Neighbors (KNN) classification project using Scikit-learn** on the classic Wine dataset.

This project builds upon my earlier **KNN implementation from scratch** by moving from manually implementing the algorithm to using a production-ready machine learning library and exploring practical techniques such as **cross-validation, hyperparameter tuning, and GridSearchCV**.

The goal is to understand how KNN is applied in a complete machine learning workflow using Scikit-learn.

---

## ✨ Project Highlights

* Exploratory Data Analysis
* Feature correlation analysis
* Class distribution analysis
* Outlier visualization
* Train-Test Split
* Feature Standardization
* KNN Classification using Scikit-learn
* Confusion Matrix
* Precision, Recall & F1-Score
* Manual K-value experimentation
* 5-Fold Cross Validation
* Hyperparameter Tuning
* GridSearchCV
* Comparison of KNN configurations
* Final evaluation on an unseen test set

---

## 🧠 What is KNN?

**K-Nearest Neighbors (KNN)** is a supervised machine learning algorithm that can be used for both classification and regression.

For classification, KNN predicts the class of a new sample by looking at its **K nearest training samples** and selecting the class with the strongest vote.

### Basic workflow

```text
New Data Point
      ↓
Calculate Distance to Training Samples
      ↓
Find K Nearest Neighbors
      ↓
Collect Neighbor Labels
      ↓
Majority Voting
      ↓
Predicted Class
```

Unlike many machine learning algorithms, KNN does not learn an explicit mathematical model during training. Instead, it relies heavily on the training data and distance calculations during prediction.

---

# 📊 Dataset

The project uses the **Wine dataset** provided by Scikit-learn.

The dataset originates from the UCI Machine Learning Repository.

| Property       |     Value |
| -------------- | --------: |
| Samples        |       178 |
| Features       |        13 |
| Classes        |         3 |
| Feature Type   | Numerical |
| Missing Values |      None |
| Duplicate Rows |      None |

The three target classes are represented as:

```text
Class 0
Class 1
Class 2
```

### Features

The dataset contains 13 chemical measurements:

* Alcohol
* Malic Acid
* Ash
* Alcalinity of Ash
* Magnesium
* Total Phenols
* Flavanoids
* Nonflavanoid Phenols
* Proanthocyanins
* Color Intensity
* Hue
* OD280/OD315 of Diluted Wines
* Proline

The dataset was loaded directly through Scikit-learn:

```python
from sklearn.datasets import load_wine

wine = load_wine()
```

No external CSV file is required.

---

# 🔍 Exploratory Data Analysis

Several EDA techniques were performed before building the model.

### Dataset Inspection

The dataset was converted into a Pandas DataFrame:

```python
df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

df["target"] = wine.target
```

The following were examined:

* Dataset shape
* Data types
* Missing values
* Descriptive statistics
* Target distribution
* Duplicate rows
* Feature correlations
* Feature distributions
* Potential outliers

---

## 📈 Class Distribution

The target distribution is:

| Class   | Samples |
| ------- | ------: |
| Class 0 |      59 |
| Class 1 |      71 |
| Class 2 |      48 |

The classes are reasonably balanced, with no severe class imbalance.

---

## 🔗 Correlation Analysis

A correlation matrix and heatmap were used to understand relationships between the numerical features and the target.

Some of the strongest feature-target correlations included:

| Feature           | Correlation with Target |
| ----------------- | ----------------------: |
| Flavanoids        |                   -0.85 |
| OD280/OD315       |                   -0.79 |
| Total Phenols     |                   -0.72 |
| Proline           |                   -0.63 |
| Hue               |                   -0.62 |
| Alcalinity of Ash |                   +0.52 |

Strong relationships were also observed between several features.

For example:

```text
Total Phenols ↔ Flavanoids ≈ 0.86
Flavanoids ↔ OD280/OD315 ≈ 0.79
```

---

# 📦 Feature Distribution & Outliers

Boxplots were used to inspect the distributions of the 13 numerical features.

One important observation was that the features operate on **very different numerical scales**.

For example:

```text
Alcohol          → approximately 11–15
Magnesium        → approximately 70–160
Proline          → approximately 278–1680
Hue              → approximately 0.5–1.7
```

This is especially important for KNN because it is a **distance-based algorithm**.

A feature with a much larger numerical scale can disproportionately influence the calculated distance.

---

# ⚙️ Data Preparation

The dataset was divided into features and target:

```python
X = df.drop(columns="target")
y = df["target"]
```

The data was then split into:

```text
80% Training
20% Testing
```

with stratification:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Final dimensions:

```text
X_train → (142, 13)
X_test  → (36, 13)
```

---

# 📏 Feature Standardization

Because KNN relies on distance calculations, feature standardization was performed using `StandardScaler`.

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler was fitted **only on the training data** and then used to transform the test data.

This prevents information from the test set from being used during the initial preprocessing stage.

---

# 🤖 Initial KNN Model

The first Scikit-learn KNN model used:

```python
KNeighborsClassifier(n_neighbors=3)
```

The model was trained using the standardized training data:

```python
knn.fit(X_train_scaled, y_train)
```

Predictions were then generated using:

```python
y_pred = knn.predict(X_test_scaled)
```

The initial model achieved:

```text
Test Accuracy: 97.22%
```

---

# 📊 Initial Model Evaluation

The initial KNN model was evaluated using:

* Accuracy
* Confusion Matrix
* Precision
* Recall
* F1-Score

The confusion matrix showed only **one incorrect prediction** among the 36 test samples.

### Initial Classification Report

| Class   | Precision | Recall | F1-Score |
| ------- | --------: | -----: | -------: |
| Class 0 |      0.92 |   1.00 |     0.96 |
| Class 1 |      1.00 |   0.93 |     0.96 |
| Class 2 |      1.00 |   1.00 |     1.00 |

Overall:

```text
Accuracy: 97.22%
Macro F1: 0.97
```

---

# 🎯 K-Value Experimentation

Different values of K were tested:

```text
1, 3, 5, 7, 9, 11, 13, 15
```

Initial test-set results were:

|  K | Test Accuracy |
| -: | ------------: |
|  1 |        97.22% |
|  3 |        97.22% |
|  5 |        97.22% |
|  7 |       100.00% |
|  9 |       100.00% |
| 11 |       100.00% |
| 13 |       100.00% |
| 15 |       100.00% |

These results demonstrated how changing the neighborhood size can affect KNN predictions.

However, the test set was **not used as the final basis for selecting K**.

---

# 🔄 5-Fold Cross Validation

5-Fold Cross Validation was then used to evaluate different values of K using the training data.

The results were:

|  K | Mean CV Accuracy |
| -: | ---------------: |
|  1 |           93.67% |
|  3 |           94.41% |
|  5 |           95.10% |
|  7 |           95.79% |
|  9 |           95.07% |
| 11 |       **97.19%** |
| 13 |       **97.19%** |
| 15 |           96.50% |

The best-performing values were:

```text
K = 11
K = 13
```

Both achieved:

```text
Mean CV Accuracy = 97.19%
```

`K = 11` was selected as the simpler choice between the tied configurations.

---

# 🔎 GridSearchCV

To explore KNN hyperparameters more extensively, `GridSearchCV` was used.

The search space included:

```python
param_grid = {
    "n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"]
}
```

This produced:

```text
8 K values
× 2 weighting methods
× 2 distance metrics
= 32 configurations
```

Using 5-Fold Cross Validation:

```text
32 × 5 = 160 fits
```

---

## ⚖️ KNN Weighting Strategies

Two weighting strategies were compared.

### Uniform

Every neighbor contributes equally:

```python
weights="uniform"
```

For example, with K = 5, every neighbor gets one vote.

### Distance

Closer neighbors receive greater influence:

```python
weights="distance"
```

The influence of a neighbor decreases as its distance from the query point increases.

---

# 🏆 Best GridSearchCV Configuration

GridSearchCV selected:

```text
Metric       → Manhattan
K            → 9
Weights      → Uniform
```

Best cross-validation performance:

```text
98.62%
```

This was higher than the manually tuned KNN result of:

```text
97.19%
```

---

# 🧪 Final Model Evaluation

The best model discovered by GridSearchCV was evaluated on the untouched test set.

### Final Results

| Metric                |         Result |
| --------------------- | -------------: |
| Algorithm             | KNN Classifier |
| Best K                |              9 |
| Weights               |        Uniform |
| Distance Metric       |      Manhattan |
| Mean CV Accuracy      |     **98.62%** |
| Test Accuracy         |    **100.00%** |
| Test Samples          |             36 |
| Correct Predictions   |             36 |
| Incorrect Predictions |              0 |

The final model correctly classified all 36 test samples.

### Final Classification Report

| Class   | Precision | Recall | F1-Score |
| ------- | --------: | -----: | -------: |
| Class 0 |      1.00 |   1.00 |     1.00 |
| Class 1 |      1.00 |   1.00 |     1.00 |
| Class 2 |      1.00 |   1.00 |     1.00 |

```text
Accuracy  = 1.00
Macro F1  = 1.00
Weighted F1 = 1.00
```

---

# 🧠 Important Interpretation of the Results

The **100% test accuracy should not be interpreted as proof that KNN will always achieve 100% accuracy on unseen data**.

The test set contains only:

```text
36 samples
```

Therefore, one incorrect prediction would change the accuracy from:

```text
100.00%
```

to:

```text
97.22%
```

The **98.62% mean cross-validation accuracy** provides a more useful estimate of expected performance because it is averaged across multiple validation folds.

The final result should therefore be interpreted as:

> The tuned KNN model achieved **98.62% mean cross-validation accuracy** and **100% accuracy on the held-out test set**.

---

# 🧮 Cross Validation & Model Fitting

The manual K-value experiment evaluated:

```text
8 K values × 5 folds = 40 fits
```

The GridSearchCV experiment evaluated:

```text
32 configurations × 5 folds = 160 fits
```

This demonstrated how automated hyperparameter search can efficiently evaluate multiple combinations.

---

# 🛠️ Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**
* **Jupyter Notebook**

### Scikit-learn Components

```text
load_wine
train_test_split
StandardScaler
KNeighborsClassifier
accuracy_score
confusion_matrix
classification_report
cross_val_score
GridSearchCV
```

---

# 📂 Project Structure

```text
knn-wine-classification/
│
├── knn_wine_classification.ipynb
├── README.md
└── .gitignore
```

---

# 💡 Key Learning Outcomes

Through this project, I learned:

* How to use Scikit-learn's KNN implementation
* Why KNN requires feature scaling
* How `StandardScaler` works in a train-test workflow
* How KNN classification uses neighbor voting
* How changing K affects model behavior
* How to perform 5-Fold Cross Validation
* How to select hyperparameters using validation performance
* How `weights="uniform"` differs from `weights="distance"`
* How Euclidean and Manhattan distance differ
* How `GridSearchCV` searches multiple hyperparameter combinations
* How to calculate and interpret classification metrics
* Why a single test-set accuracy should not be overinterpreted
* The difference between validation performance and final test performance
* How to evaluate a tuned model on unseen data

---

# 🔬 KNN: From Scratch → Scikit-learn

This project follows my previous KNN learning project.

### Previous Project

**KNN Iris Classification — From Scratch**

Implemented manually:

```text
Distance Calculation
        ↓
Nearest Neighbor Selection
        ↓
Majority Voting
        ↓
Prediction
```

### This Project

The same algorithm is now handled by Scikit-learn:

```python
KNeighborsClassifier()
```

This allowed me to focus more on the **machine learning workflow**:

```text
EDA
 ↓
Preprocessing
 ↓
Train/Test Split
 ↓
Scaling
 ↓
Model Training
 ↓
Cross Validation
 ↓
Hyperparameter Tuning
 ↓
GridSearchCV
 ↓
Final Evaluation
```

This progression helped me understand not only **how KNN works internally**, but also how KNN is used in a practical Scikit-learn workflow.

---

# 🚀 Future Improvements

Possible extensions include:

* Implement distance-weighted KNN from scratch
* Compare additional distance metrics
* Explore KNN regression
* Test KNN on a larger real-world dataset
* Use a preprocessing Pipeline for leakage-safe cross-validation
* Compare KNN with other classification algorithms
* Analyze computational performance for larger datasets

---

# 🌱 Machine Learning Journey

### Completed

* Linear Regression
* Logistic Regression
* Decision Trees
* Random Forest
* K-Nearest Neighbors

### KNN Projects

* ✅ Iris Classification — KNN From Scratch
* ✅ Wine Classification — KNN with Scikit-learn

### Next

* Support Vector Machines
* Naive Bayes
* KNN Regression
* K-Means Clustering
* PCA
* Advanced Model Evaluation

---

# 👨‍💻 Built By

**Hemanth M**

Computer Science Student | Machine Learning Enthusiast

---

⭐ If you're exploring machine learning fundamentals, feel free to check out the other projects in my repository.
