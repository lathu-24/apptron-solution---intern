# =====================================================
# Day 66B - Hyperparameter Experiment Lab
# Decision Tree Parameter Experiment
# =====================================================

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# -----------------------------------------------------
# 1. Load Breast Cancer Dataset
# -----------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("=" * 55)
print("DECISION TREE HYPERPARAMETER EXPERIMENT")
print("=" * 55)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", X.shape)


# -----------------------------------------------------
# 2. Split Features and Target
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# -----------------------------------------------------
# 3. Define max_depth Values
# -----------------------------------------------------

max_depth_values = [2, 3, 5, 8, 10, None]

results = []


# -----------------------------------------------------
# 4. Train Decision Tree Models
# -----------------------------------------------------

print("\nRunning Decision Tree Experiments...")

for depth in max_depth_values:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Training Predictions
    train_predictions = model.predict(X_train)

    # Testing Predictions
    test_predictions = model.predict(X_test)

    # Calculate Accuracy
    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    # Store Results
    results.append({
        "max_depth": str(depth),
        "training_accuracy": round(train_accuracy * 100, 2),
        "testing_accuracy": round(test_accuracy * 100, 2)
    })

    print(
        f"max_depth={depth} | "
        f"Training: {train_accuracy * 100:.2f}% | "
        f"Testing: {test_accuracy * 100:.2f}%"
    )


# -----------------------------------------------------
# 5. Create Pandas DataFrame
# -----------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON TABLE ==========")

print(results_df.to_string(index=False))


# -----------------------------------------------------
# 6. Identify Best max_depth
# -----------------------------------------------------

best_index = results_df["testing_accuracy"].idxmax()

best_model = results_df.loc[best_index]

print("\n========== BEST MODEL ==========")

print("Best max_depth:", best_model["max_depth"])

print(
    "Best Testing Accuracy:",
    best_model["testing_accuracy"],
    "%"
)


# -----------------------------------------------------
# 7. Calculate Accuracy Difference
# -----------------------------------------------------

results_df["accuracy_difference"] = (
    results_df["training_accuracy"]
    - results_df["testing_accuracy"]
).round(2)

print("\n========== TRAINING VS TESTING ==========")

print(
    results_df[
        ["max_depth", "training_accuracy",
         "testing_accuracy", "accuracy_difference"]
    ].to_string(index=False)
)


# -----------------------------------------------------
# 8. Save Results
# -----------------------------------------------------

results_df.to_csv(
    "day66B_decision_tree_results.csv",
    index=False
)

print("\nResults saved to day66B_decision_tree_results.csv")


# -----------------------------------------------------
# 9. Explanation
# -----------------------------------------------------

print("\n========== EXPERIMENT EXPLANATION ==========")

print("""
Training Accuracy:
Measures how accurately the model predicts the data
used during training.

Testing Accuracy:
Measures how accurately the model predicts unseen data.

Why are they different?

A Decision Tree with a large max_depth can learn complex
patterns and may memorize training data.

This can result in high training accuracy but lower
testing accuracy. This problem is called overfitting.

A smaller max_depth creates a simpler tree, which may
generalize better but can also underfit the data.
""")


# -----------------------------------------------------
# 10. Conclusion
# -----------------------------------------------------

print("\n========== CONCLUSION ==========")

print(
    f"The best max_depth value in this experiment is "
    f"{best_model['max_depth']} with "
    f"{best_model['testing_accuracy']}% testing accuracy."
)

print("\nExperiment Completed Successfully!")