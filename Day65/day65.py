# ============================================================
# FINAL PRACTICAL PROJECT
# Complete Machine Learning Hyperparameter Optimization System
#
# Models:
# 1. Logistic Regression
# 2. Decision Tree
# 3. KNN
# 4. Random Forest
#
# ============================================================

import os
import time
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

baseline_models = {}
tuned_models = {}

baseline_results = []
tuned_results = []

hyperparameter_results = []


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 60)
print("PART 1 - DATA PREPARATION")
print("=" * 60)

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(data.target, name="target")

print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(X.shape)

print("\nFirst Five Records:")
print(X.head())

print("\nDataset Information:")
print(X.info())

print("\nStatistical Summary:")
print(X.describe())

print("\nMissing Values:")
print(X.isnull().sum().sum())

print("\nClass Distribution:")
print(y.value_counts())

print("\nClass Names:")
print(data.target_names)


# ============================================================
# 3. SPLIT DATASET
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Dataset:", X_train.shape)
print("Testing Dataset:", X_test.shape)


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X_test, y_test, model_name, model_type):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(y_test, predictions)

    results = {
        "Model": model_name,
        "Type": model_type,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    return results, cm


# ============================================================
# 5. PART 2 - BUILD BASELINE MODELS
# ============================================================

print("\n" + "=" * 60)
print("PART 2 - BASELINE MODEL TRAINING")
print("=" * 60)


# Logistic Regression Baseline
# StandardScaler is used because Logistic Regression
# is sensitive to feature scales.

baseline_models["Logistic Regression"] = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE
    ))
])


# Decision Tree Baseline

baseline_models["Decision Tree"] = DecisionTreeClassifier(
    random_state=RANDOM_STATE
)


# KNN Baseline
# StandardScaler is used because KNN uses distance calculations.

baseline_models["KNN"] = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])


# Random Forest Baseline

baseline_models["Random Forest"] = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)


baseline_confusion_matrices = {}

for name, model in baseline_models.items():

    print(f"\nTraining Baseline {name}...")

    start_time = time.time()

    model.fit(X_train, y_train)

    execution_time = time.time() - start_time

    results, cm = evaluate_model(
        model,
        X_test,
        y_test,
        name,
        "Baseline"
    )

    results["Training Time"] = execution_time

    baseline_results.append(results)

    baseline_confusion_matrices[name] = cm

    print("Accuracy:", round(results["Accuracy"] * 100, 2), "%")

    print("Training Time:", round(execution_time, 2), "seconds")


# ============================================================
# 6. PART 3 - HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 60)
print("PART 3 - HYPERPARAMETER OPTIMIZATION")
print("=" * 60)


# ------------------------------------------------------------
# 6.1 LOGISTIC REGRESSION - GRID SEARCH
# ------------------------------------------------------------

print("\nOptimizing Logistic Regression...")

logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE
    ))
])

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

start_time = time.time()

logistic_search.fit(X_train, y_train)

logistic_time = time.time() - start_time

tuned_models["Logistic Regression"] = (
    logistic_search.best_estimator_
)

print("Best Parameters:", logistic_search.best_params_)

print("Best CV Score:", round(logistic_search.best_score_ * 100, 2), "%")

hyperparameter_results.append({
    "Model": "Logistic Regression",
    "Tuning Method": "GridSearchCV",
    "Best Parameters": str(logistic_search.best_params_),
    "Best CV Score": logistic_search.best_score_,
    "Search Time": logistic_time
})


# ------------------------------------------------------------
# 6.2 DECISION TREE - GRID SEARCH
# ------------------------------------------------------------

print("\nOptimizing Decision Tree...")

decision_tree = DecisionTreeClassifier(
    random_state=RANDOM_STATE
)

decision_tree_grid = {
    "max_depth": [2, 3, 5, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"]
}

decision_tree_search = GridSearchCV(
    estimator=decision_tree,
    param_grid=decision_tree_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

start_time = time.time()

decision_tree_search.fit(X_train, y_train)

decision_tree_time = time.time() - start_time

tuned_models["Decision Tree"] = (
    decision_tree_search.best_estimator_
)

print("Best Parameters:", decision_tree_search.best_params_)

print("Best CV Score:", round(
    decision_tree_search.best_score_ * 100, 2
), "%")

hyperparameter_results.append({
    "Model": "Decision Tree",
    "Tuning Method": "GridSearchCV",
    "Best Parameters": str(decision_tree_search.best_params_),
    "Best CV Score": decision_tree_search.best_score_,
    "Search Time": decision_tree_time
})


# ------------------------------------------------------------
# 6.3 KNN - GRID SEARCH WITH PIPELINE
# ------------------------------------------------------------

print("\nOptimizing KNN...")

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])

knn_grid = {
    "model__n_neighbors": [3, 5, 7, 9, 11, 13],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"]
}

knn_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

start_time = time.time()

knn_search.fit(X_train, y_train)

knn_time = time.time() - start_time

tuned_models["KNN"] = knn_search.best_estimator_

print("Best Parameters:", knn_search.best_params_)

print("Best CV Score:", round(knn_search.best_score_ * 100, 2), "%")

hyperparameter_results.append({
    "Model": "KNN",
    "Tuning Method": "GridSearchCV + Pipeline",
    "Best Parameters": str(knn_search.best_params_),
    "Best CV Score": knn_search.best_score_,
    "Search Time": knn_time
})


# ------------------------------------------------------------
# 6.4 RANDOM FOREST - RANDOMIZED SEARCH
# ------------------------------------------------------------

print("\nOptimizing Random Forest...")

random_forest = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)

random_forest_parameters = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

random_forest_search = RandomizedSearchCV(
    estimator=random_forest,
    param_distributions=random_forest_parameters,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

start_time = time.time()

random_forest_search.fit(X_train, y_train)

random_forest_time = time.time() - start_time

tuned_models["Random Forest"] = (
    random_forest_search.best_estimator_
)

print("Best Parameters:", random_forest_search.best_params_)

print("Best CV Score:", round(
    random_forest_search.best_score_ * 100, 2
), "%")

hyperparameter_results.append({
    "Model": "Random Forest",
    "Tuning Method": "RandomizedSearchCV",
    "Best Parameters": str(random_forest_search.best_params_),
    "Best CV Score": random_forest_search.best_score_,
    "Search Time": random_forest_time
})


# ============================================================
# 7. PART 4 - EVALUATE TUNED MODELS
# ============================================================

print("\n" + "=" * 60)
print("PART 4 - TUNED MODEL EVALUATION")
print("=" * 60)

tuned_confusion_matrices = {}

for name, model in tuned_models.items():

    print(f"\nEvaluating Tuned {name}...")

    results, cm = evaluate_model(
        model,
        X_test,
        y_test,
        name,
        "Tuned"
    )

    tuned_results.append(results)

    tuned_confusion_matrices[name] = cm

    print("Accuracy:", round(results["Accuracy"] * 100, 2), "%")

    print("Precision:", round(results["Precision"], 4))

    print("Recall:", round(results["Recall"], 4))

    print("F1 Score:", round(results["F1 Score"], 4))

    print("\nConfusion Matrix:")
    print(cm)


# ============================================================
# 8. CREATE COMPARISON TABLES
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

baseline_df = pd.DataFrame(baseline_results)

tuned_df = pd.DataFrame(tuned_results)

complete_df = pd.concat(
    [baseline_df, tuned_df],
    ignore_index=True
)

print("\nBaseline Results:")
print(baseline_df.round(4).to_string(index=False))

print("\nTuned Results:")
print(tuned_df.round(4).to_string(index=False))

print("\nComplete Model Comparison:")
print(complete_df.round(4).to_string(index=False))


# ============================================================
# 9. SAVE CSV RESULTS
# ============================================================

baseline_df.to_csv(
    os.path.join(OUTPUT_DIR, "baseline_results.csv"),
    index=False
)

tuned_df.to_csv(
    os.path.join(OUTPUT_DIR, "tuned_results.csv"),
    index=False
)

complete_df.to_csv(
    os.path.join(OUTPUT_DIR, "complete_model_comparison.csv"),
    index=False
)

hyperparameter_df = pd.DataFrame(hyperparameter_results)

hyperparameter_df.to_csv(
    os.path.join(OUTPUT_DIR, "hyperparameter_results.csv"),
    index=False
)

print("\nCSV results saved successfully!")


# ============================================================
# 10. PART 5 - VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("PART 5 - MODEL VISUALIZATION")
print("=" * 60)


# ------------------------------------------------------------
# 10.1 ACCURACY COMPARISON
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))

sns.barplot(
    data=complete_df,
    x="Model",
    y="Accuracy",
    hue="Type"
)

plt.title("Baseline vs Tuned Model Accuracy")

plt.ylabel("Accuracy")

plt.ylim(0, 1.05)

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png")
)

plt.close()


# ------------------------------------------------------------
# 10.2 PRECISION AND RECALL COMPARISON
# ------------------------------------------------------------

precision_recall_df = complete_df.melt(
    id_vars=["Model", "Type"],
    value_vars=["Precision", "Recall"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=precision_recall_df,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Precision and Recall Comparison")

plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "precision_recall_comparison.png")
)

plt.close()


# ------------------------------------------------------------
# 10.3 F1 SCORE COMPARISON
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))

sns.barplot(
    data=complete_df,
    x="Model",
    y="F1 Score",
    hue="Type"
)

plt.title("Baseline vs Tuned F1 Score")

plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "f1_score_comparison.png")
)

plt.close()


# ------------------------------------------------------------
# 10.4 CONFUSION MATRICES
# ------------------------------------------------------------

fig, axes = plt.subplots(2, 4, figsize=(18, 9))

model_names = list(baseline_models.keys())

for index, name in enumerate(model_names):

    sns.heatmap(
        baseline_confusion_matrices[name],
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0, index]
    )

    axes[0, index].set_title(f"Baseline {name}")

    sns.heatmap(
        tuned_confusion_matrices[name],
        annot=True,
        fmt="d",
        cmap="Greens",
        ax=axes[1, index]
    )

    axes[1, index].set_title(f"Tuned {name}")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrices.png")
)

plt.close()


print("\nAll visualization charts saved successfully!")


# ============================================================
# 11. IDENTIFY BEST MODEL
# ============================================================

best_index = tuned_df["Accuracy"].idxmax()

best_model_result = tuned_df.loc[best_index]

best_model_name = best_model_result["Model"]

print("\n" + "=" * 60)
print("BEST PERFORMING MODEL")
print("=" * 60)

print("Best Model:", best_model_name)

print(
    "Test Accuracy:",
    round(best_model_result["Accuracy"] * 100, 2),
    "%"
)


# ============================================================
# 12. BASELINE VS TUNED IMPROVEMENT
# ============================================================

print("\n" + "=" * 60)
print("MODEL IMPROVEMENT ANALYSIS")
print("=" * 60)

improvement_results = []

for name in baseline_models.keys():

    baseline_accuracy = baseline_df[
        baseline_df["Model"] == name
    ]["Accuracy"].values[0]

    tuned_accuracy = tuned_df[
        tuned_df["Model"] == name
    ]["Accuracy"].values[0]

    improvement = (
        tuned_accuracy - baseline_accuracy
    ) * 100

    improvement_results.append({
        "Model": name,
        "Baseline Accuracy": round(baseline_accuracy * 100, 2),
        "Tuned Accuracy": round(tuned_accuracy * 100, 2),
        "Improvement (percentage points)": round(improvement, 2)
    })

    print(
        f"{name}: {improvement:.2f} percentage points"
    )

improvement_df = pd.DataFrame(improvement_results)

improvement_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_improvement.csv"),
    index=False
)


# ============================================================
# 13. PART 6 - GENERATE FINAL REPORT
# ============================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "final_report.txt"
)

with open(report_path, "w") as report:

    report.write(
        "COMPLETE MACHINE LEARNING HYPERPARAMETER OPTIMIZATION SYSTEM\n"
    )

    report.write("=" * 65 + "\n\n")

    report.write("DATASET INFORMATION\n")
    report.write("-" * 40 + "\n")

    report.write(f"Dataset: Breast Cancer Wisconsin Dataset\n")
    report.write(f"Total Records: {len(X)}\n")
    report.write(f"Total Features: {X.shape[1]}\n")
    report.write(f"Training Records: {len(X_train)}\n")
    report.write(f"Testing Records: {len(X_test)}\n\n")

    report.write("HYPERPARAMETER TUNING RESULTS\n")
    report.write("-" * 40 + "\n")

    for result in hyperparameter_results:

        report.write(f"\nModel: {result['Model']}\n")

        report.write(
            f"Tuning Method: {result['Tuning Method']}\n"
        )

        report.write(
            f"Best Parameters: {result['Best Parameters']}\n"
        )

        report.write(
            f"Best CV Score: {result['Best CV Score']:.4f}\n"
        )

    report.write("\n\nMODEL PERFORMANCE COMPARISON\n")
    report.write("-" * 40 + "\n")

    report.write(
        complete_df.round(4).to_string(index=False)
    )

    report.write("\n\nMODEL IMPROVEMENT\n")
    report.write("-" * 40 + "\n")

    report.write(
        improvement_df.to_string(index=False)
    )

    report.write("\n\nFINAL ANALYSIS\n")
    report.write("-" * 40 + "\n")

    report.write(
        f"\nBest tuned model: {best_model_name}\n"
    )

    report.write(
        f"Best test accuracy: "
        f"{best_model_result['Accuracy'] * 100:.2f}%\n"
    )

    report.write(
        "\nTuning methods used:\n"
        "- Logistic Regression: GridSearchCV with StandardScaler Pipeline\n"
        "- Decision Tree: GridSearchCV\n"
        "- KNN: GridSearchCV with StandardScaler Pipeline\n"
        "- Random Forest: RandomizedSearchCV\n"
    )

    report.write(
        "\nConclusion:\n"
        "Four machine learning models were trained and evaluated. "
        "Hyperparameter tuning was applied to each model. "
        "The baseline and tuned models were compared using "
        "accuracy, precision, recall and F1-score. "
        "The best model was selected based on test accuracy. "
        "The final recommendation should also consider "
        "precision, recall, F1-score and the consequences "
        "of false positive and false negative predictions.\n"
    )


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)

print("FINAL PROJECT COMPLETED SUCCESSFULLY!")

print("=" * 60)

print("\nGenerated Files:")

for filename in os.listdir(OUTPUT_DIR):

    print("-", filename)

print("\nFinal Report:", report_path)

print("\nBest Model:", best_model_name)

print(
    "Best Accuracy:",
    round(best_model_result["Accuracy"] * 100, 2),
    "%"
)

print("\nThank you! Project execution completed.")