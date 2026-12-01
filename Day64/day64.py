# Day 64 - KNN Pipeline Optimization System
# KNN Advanced Optimization System

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Breast Cancer Dataset Loaded Successfully!")
print("Dataset Shape:", X.shape)


# --------------------------------------------------
# 2. Split Dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# --------------------------------------------------
# 3. Create Default KNN Model
# --------------------------------------------------

default_model = KNeighborsClassifier()

default_model.fit(X_train, y_train)

default_predictions = default_model.predict(X_test)


# --------------------------------------------------
# 4. Evaluate Default Model
# --------------------------------------------------

default_accuracy = accuracy_score(y_test, default_predictions)
default_precision = precision_score(y_test, default_predictions)
default_recall = recall_score(y_test, default_predictions)
default_f1 = f1_score(y_test, default_predictions)
default_cm = confusion_matrix(y_test, default_predictions)


print("\n========== DEFAULT KNN RESULTS ==========")

print("Accuracy :", round(default_accuracy * 100, 2), "%")
print("Precision:", round(default_precision, 4))
print("Recall   :", round(default_recall, 4))
print("F1 Score :", round(default_f1, 4))

print("\nDefault Confusion Matrix:")
print(default_cm)


# --------------------------------------------------
# 5. Create Pipeline
# --------------------------------------------------

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])


# --------------------------------------------------
# 6. Define Parameter Grid
# --------------------------------------------------

parameter_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 13],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}


# --------------------------------------------------
# 7. Grid Search with 5-Fold Cross Validation
# --------------------------------------------------

grid_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=parameter_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)


# --------------------------------------------------
# 8. Train Grid Search
# --------------------------------------------------

print("\nRunning KNN Grid Search...")

grid_search.fit(X_train, y_train)


# --------------------------------------------------
# 9. Display Best Parameters
# --------------------------------------------------

print("\n========== BEST KNN PARAMETERS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation Score:")
print(round(grid_search.best_score_ * 100, 2), "%")


# --------------------------------------------------
# 10. Evaluate Tuned Pipeline
# --------------------------------------------------

best_model = grid_search.best_estimator_

tuned_predictions = best_model.predict(X_test)


# --------------------------------------------------
# 11. Calculate Tuned Model Metrics
# --------------------------------------------------

tuned_accuracy = accuracy_score(y_test, tuned_predictions)

tuned_precision = precision_score(y_test, tuned_predictions)

tuned_recall = recall_score(y_test, tuned_predictions)

tuned_f1 = f1_score(y_test, tuned_predictions)

tuned_cm = confusion_matrix(y_test, tuned_predictions)


print("\n========== TUNED KNN RESULTS ==========")

print("Accuracy :", round(tuned_accuracy * 100, 2), "%")
print("Precision:", round(tuned_precision, 4))
print("Recall   :", round(tuned_recall, 4))
print("F1 Score :", round(tuned_f1, 4))

print("\nTuned Confusion Matrix:")
print(tuned_cm)


# --------------------------------------------------
# 12. Classification Report
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    tuned_predictions,
    target_names=data.target_names
))


# --------------------------------------------------
# 13. Model Comparison
# --------------------------------------------------

comparison_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Default KNN": [
        default_accuracy,
        default_precision,
        default_recall,
        default_f1
    ],
    "Tuned KNN Pipeline": [
        tuned_accuracy,
        tuned_precision,
        tuned_recall,
        tuned_f1
    ]
})

print("\n========== MODEL COMPARISON ==========")

print(comparison_df.round(4).to_string(index=False))


# --------------------------------------------------
# 14. Accuracy Improvement
# --------------------------------------------------

accuracy_improvement = (tuned_accuracy - default_accuracy) * 100

print("\nAccuracy Improvement:",
      round(accuracy_improvement, 2),
      "percentage points")


# --------------------------------------------------
# 15. Save Results
# --------------------------------------------------

comparison_df.to_csv("day64_knn_model_comparison.csv", index=False)

pd.DataFrame(
    tuned_cm,
    index=data.target_names,
    columns=data.target_names
).to_csv("day64_tuned_confusion_matrix.csv")

print("\nResults saved successfully!")


# --------------------------------------------------
# 16. Conclusion
# --------------------------------------------------

print("\n========== CONCLUSION ==========")

if tuned_accuracy > default_accuracy:
    print("The optimized KNN Pipeline performed better than the default model.")

elif tuned_accuracy == default_accuracy:
    print("Both models achieved the same test accuracy.")

else:
    print("The optimized Pipeline did not improve test accuracy.")

print("KNN Pipeline Optimization completed successfully!")