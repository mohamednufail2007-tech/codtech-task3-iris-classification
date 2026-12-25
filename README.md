# Iris Species Classification

## Internship Details
- **INTERN ID:** 7125 *(CodTech account ID — verify against your Offer Letter)*
- **FULL NAME:** M Mohamed Nufail
- **NO. OF WEEKS:** 4 Weeks *(verify against your Offer Letter)*
- **PROJECT NAME:** Iris Species Classification
- **DOMAIN:** Data Science Intern — CODTECH IT SOLUTIONS
- **PROJECT SCOPE:** Perform exploratory analysis and multi-class classification on the Iris flower dataset (`Setosa`, `Versicolor`, `Virginica`), comparing 5 machine learning models using 5-fold cross-validation, test accuracy, confusion matrix, and feature importance analysis.

## Project Structure
```
task3-iris-species-classification/
├── data/
│   └── iris.csv
├── outputs/
│   ├── model_comparison.csv
│   ├── classification_summary.txt
│   ├── 01_iris_pairplot.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_model_comparison.png
│   └── 04_confusion_and_importance.png
├── main.py
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Outputs & Visualizations

### 1. Feature Pairplot by Species
![Iris Pairplot](outputs/01_iris_pairplot.png)

### 2. Feature Correlation Heatmap
![Correlation Heatmap](outputs/02_correlation_heatmap.png)

### 3. Classifier Accuracy Comparison
![Model Comparison](outputs/03_model_comparison.png)

### 4. Confusion Matrix & Feature Importances
![Confusion Matrix and Feature Importances](outputs/04_confusion_and_importance.png)

## Models Compared
1. Logistic Regression (with `StandardScaler`)
2. K-Nearest Neighbors (`k=5`, with `StandardScaler`)
3. Decision Tree Classifier (`max_depth=4`)
4. Random Forest Classifier (`n_estimators=200`)
5. Support Vector Machine (`RBF` kernel, with `StandardScaler`)
