# Day 62 - Grid Search Optimization System
# Decision Tree Grid Search Optimizer

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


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
# 3. Train Default Decision Tree
# --------------------------------------------------

default_model = DecisionTreeClassifier(random_state=42)

default_model.fit(X_train, y_train)

default_predictions = default_model.predict(X_test)

default_accuracy = accuracy_score(y_test, default_predictions)

print("\n========== DEFAULT MODEL ==========")
print("Default Model Accuracy:", round(default_accuracy * 100, 2), "%")


# --------------------------------------------------
# 4. Define Hyperparameter Grid
# --------------------------------------------------

parameter_grid = {
    "max_depth": [2, 3, 5, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"]
}


# --------------------------------------------------
# 5. Create Grid Search
# --------------------------------------------------

decision_tree = DecisionTreeClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=decision_tree,
    param_grid=parameter_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)


# --------------------------------------------------
# 6. Fit Grid Search Using Training Data
# --------------------------------------------------

print("\nRunning Grid Search...")

grid_search.fit(X_train, y_train)


# --------------------------------------------------
# 7. Display Best Parameters
# --------------------------------------------------

print("\n========== GRID SEARCH RESULTS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation Score:")
print(round(grid_search.best_score_ * 100, 2), "%")


# --------------------------------------------------
# 8. Evaluate Tuned Model
# --------------------------------------------------

best_model = grid_search.best_estimator_

tuned_predictions = best_model.predict(X_test)

tuned_accuracy = accuracy_score(y_test, tuned_predictions)

print("\n========== TUNED MODEL ==========")

print("Tuned Model Accuracy:", round(tuned_accuracy * 100, 2), "%")


# --------------------------------------------------
# 9. Compare Default and Tuned Models
# --------------------------------------------------

comparison_df = pd.DataFrame({
    "Model": ["Default Decision Tree", "Tuned Decision Tree"],
    "Accuracy (%)": [
        round(default_accuracy * 100, 2),
        round(tuned_accuracy * 100, 2)
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 10. Accuracy Improvement
# --------------------------------------------------

improvement = (tuned_accuracy - default_accuracy) * 100

print("\nAccuracy Improvement:", round(improvement, 2), "percentage points")


# --------------------------------------------------
# 11. Save Results
# --------------------------------------------------

comparison_df.to_csv("day62_model_comparison.csv", index=False)

print("\nResults saved to day62_model_comparison.csv")


# --------------------------------------------------
# 12. Conclusion
# --------------------------------------------------

print("\n========== CONCLUSION ==========")

if tuned_accuracy > default_accuracy:

    print("Grid Search improved the Decision Tree performance.")

elif tuned_accuracy == default_accuracy:

    print("Grid Search maintained the same accuracy as the default model.")

else:

    print("Grid Search did not improve test accuracy.")

print("Experiment completed successfully!")