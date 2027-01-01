# Heart-Attack-Prediction-Model

# Heart Disease Prediction

A student machine learning project comparing five classifiers that predict heart disease from patient health data.

## Dataset

`heart.csv` (from Kaggle) contains 918 records with 11 features, including age, sex, chest pain type, resting blood pressure, cholesterol, maximum heart rate and ST slope. The target is `HeartDisease`.

## Method

1. Load the data and one-hot encode the categorical features.
2. Split into training (80%) and test (20%) sets with `random_state=42`.
3. Train K-Nearest Neighbours, SVM, Decision Tree, Random Forest and Logistic Regression.
4. Compare accuracy, precision, recall, F1-score and confusion matrices.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Random Forest | 88.6% | 91.3% | 88.8% | 90.0% |
| Logistic Regression | 85.3% | 90.0% | 84.1% | 87.0% |
| Decision Tree | 79.3% | 85.6% | 77.6% | 81.4% |
| KNN | 70.7% | 77.3% | 70.1% | 73.5% |
| SVM | 69.0% | 76.0% | 68.2% | 71.9% |

Tree-based models have no fixed random seed, so their results may vary slightly between runs.

## How to run

```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook dm.ipynb
```

Place `heart.csv` in the same folder and change the path in the data loading cell to `"heart.csv"`.

## Limitations

- Features are not scaled, which likely disadvantages KNN and SVM.
- Some cholesterol values are recorded as 0 and are probably missing data.
- Models are compared on a single test split, without cross-validation.
- This is an educational project, not clinically validated, and should not be used for medical decisions.
