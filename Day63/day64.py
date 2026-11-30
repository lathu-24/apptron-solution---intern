# Day 63 - Random Forest Random Search Optimizer

import pandas as pd
import time

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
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
# 3. Train Default Random Forest Model
# --------------------------------------------------

default_model = RandomForestClassifier(random_state=42)

start_time = time.time()

default_model.fit(X_train, y_train)

default_predictions = default_model.predict(X_test)

default_accuracy = accuracy_score(y_test, default_predictions)

default_time = time.time() - start_time

print("\n========== DEFAULT RANDOM FOREST ==========")
print("Default Accuracy:", round(default_accuracy * 100, 2), "%")
print("Execution Time:", round(default_time, 2), "seconds")


# --------------------------------------------------
# 4. Define Parameter Search Space
# --------------------------------------------------

parameter_space = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}


# --------------------------------------------------
# 5. Create Randomized Search
# --------------------------------------------------

random_forest = RandomForestClassifier(random_state=42)

random_search = RandomizedSearchCV(
    estimator=random_forest,
    param_distributions=parameter_space,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1,
    verbose=1
)


# --------------------------------------------------
# 6. Fit Randomized Search
# --------------------------------------------------

print("\nRunning Randomized Search...")

start_time = time.time()

random_search.fit(X_train, y_train)

search_time = time.time() - start_time


# --------------------------------------------------
# 7. Display Best Parameters
# --------------------------------------------------

print("\n========== RANDOM SEARCH RESULTS ==========")

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross-Validation Score:")
print(round(random_search.best_score_ * 100, 2), "%")

print("\nRandom Search Execution Time:")
print(round(search_time, 2), "seconds")


# --------------------------------------------------
# 8. Evaluate Tuned Model
# --------------------------------------------------

best_model = random_search.best_estimator_

start_time = time.time()

tuned_predictions = best_model.predict(X_test)

tuned_accuracy = accuracy_score(y_test, tuned_predictions)

tuned_prediction_time = time.time() - start_time

print("\n========== TUNED RANDOM FOREST ==========")

print("Tuned Accuracy:", round(tuned_accuracy * 100, 2), "%")


# --------------------------------------------------
# 9. Compare Models
# --------------------------------------------------

comparison_df = pd.DataFrame({
    "Model": [
        "Default Random Forest",
        "Tuned Random Forest"
    ],
    "Accuracy (%)": [
        round(default_accuracy * 100, 2),
        round(tuned_accuracy * 100, 2)
    ],
    "Training/Search Time (seconds)": [
        round(default_time, 2),
        round(search_time, 2)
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

comparison_df.to_csv(
    "day63_random_forest_comparison.csv",
    index=False
)

results_df = pd.DataFrame(random_search.cv_results_)

results_df.to_csv(
    "day63_random_search_all_results.csv",
    index=False
)

print("\nResults saved successfully!")


# --------------------------------------------------
# 12. Conclusion
# --------------------------------------------------

print("\n========== CONCLUSION ==========")

if tuned_accuracy > default_accuracy:

    print("RandomizedSearchCV improved model accuracy.")

elif tuned_accuracy == default_accuracy:

    print("The tuned model achieved the same accuracy as the default model.")

else:

    print("The tuned model did not improve test accuracy.")

print("Random Forest optimization completed successfully!")