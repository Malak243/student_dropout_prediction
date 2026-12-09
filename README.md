# Student Dropout Prediction

Predicting whether a university student will graduate, drop out, or remain enrolled, from academic and demographic records collected at enrolment.

## Dataset

UCI Machine Learning Repository, "Predict Students' Dropout and Academic Success": 4,424 students, 36 features.

| Class | Records | Share |
|---|---|---|
| Graduate | 2,209 | 49.9% |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |

The data is imbalanced and three-class, so accuracy alone is misleading: predicting "Graduate" every time already scores 49.9%.

## Approach

- Stratified 80/20 split (3,539 train / 885 test) so the class balance holds in both sets.
- `StandardScaler` inside a scikit-learn pipeline, fitted on training data only.
- Four models compared on the same split: Logistic Regression, Decision Tree, Random Forest, SVM.
- Class weighting to improve detection of the minority classes.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.768 | 0.683 |
| Random Forest | 0.767 | 0.692 |
| SVM | 0.758 | 0.678 |
| Decision Tree | 0.697 | 0.639 |

Class weighting trades a little accuracy for recall on the classes that matter:

| Model | Accuracy | Macro F1 | Enrolled recall |
|---|---|---|---|
| Logistic Regression | 0.768 | 0.683 | 0.33 |
| Logistic Regression (balanced) | 0.729 | 0.693 | 0.64 |
| Random Forest | 0.767 | 0.692 | 0.37 |
| Random Forest (balanced) | 0.777 | 0.696 | 0.35 |

The final model is the balanced Logistic Regression: 0.69 macro F1, with recall of 0.68 on Dropout, 0.64 on Enrolled and 0.79 on Graduate.

Random Forest feature importances are used to rank the variables that drive the outcome most.

## Files

- `student_dropout.ipynb`: exploration, modelling, evaluation
- `data/data.csv`: the dataset (semicolon separated)
- `requirements.txt`: dependencies

## Running it

```
pip install -r requirements.txt
jupyter notebook student_dropout.ipynb
```