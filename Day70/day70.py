# ==========================================================
# DAY 70 - COMPLETE ML CLASSIFICATION EVALUATION SYSTEM
# Dataset: Breast Cancer Wisconsin Dataset
# ==========================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==========================================================
# PART 1 - DATA PREPARATION
# ==========================================================

print("\n========================================")
print("PART 1 - DATA PREPARATION")
print("========================================")

# Load dataset
dataset = load_breast_cancer()

df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

df["target"] = dataset.target

# Explore dataset
print("\nDataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Target distribution
print("\nTarget Class Distribution:")
print(df["target"].value_counts())

print("\nTarget Class Names:")
print(dataset.target_names)

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Dataset Shape:", X_train.shape)
print("Testing Dataset Shape:", X_test.shape)


# ==========================================================
# PART 2 - MODEL TRAINING
# ==========================================================

print("\n========================================")
print("PART 2 - MODEL TRAINING")
print("========================================")

# Define four classification models

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train models
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    print(f"{name} training completed!")


# ==========================================================
# PART 3 - MODEL EVALUATION
# ==========================================================

print("\n========================================")
print("PART 3 - MODEL EVALUATION")
print("========================================")

results = []
confusion_matrices = {}

for name, model in models.items():

    print("\n----------------------------------------")
    print("MODEL:", name)
    print("----------------------------------------")

    # Generate predictions
    y_pred = model.predict(X_test)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    confusion_matrices[name] = cm

    print("\nConfusion Matrix:")
    print(cm)

    # Calculate metrics
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    print("\nPrecision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))

    # Classification report
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=dataset.target_names,
            zero_division=0
        )
    )

    # Extract false positives and false negatives
    tn, fp, fn, tp = cm.ravel()

    # Store results
    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "False Positives": fp,
        "False Negatives": fn
    })


# ==========================================================
# PART 4 - RESULTS VISUALIZATION
# ==========================================================

print("\n========================================")
print("PART 4 - RESULTS VISUALIZATION")
print("========================================")

# Create results folder
os.makedirs("results", exist_ok=True)

# Create comparison DataFrame
results_df = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON TABLE:")
print(results_df.round(4))

# Save comparison table
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ----------------------------------------------------------
# Precision, Recall and F1-Score Comparison Charts
# ----------------------------------------------------------

metrics = ["Precision", "Recall", "F1-Score"]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        results_df["Model"],
        results_df[metric]
    )

    plt.title(f"{metric} Comparison")
    plt.xlabel("Classification Models")
    plt.ylabel(metric)
    plt.ylim(0, 1.1)

    plt.xticks(rotation=15)

    # Display values above bars
    for bar in bars:

        height = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02,
            f"{height:.3f}",
            ha="center"
        )

    plt.tight_layout()

    filename = f"results/{metric.lower().replace('-', '_')}_comparison.png"

    plt.savefig(filename)

    plt.show()

    plt.close()


# ----------------------------------------------------------
# Confusion Matrix Heatmaps
# ----------------------------------------------------------

for name, cm in confusion_matrices.items():

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=dataset.target_names,
        yticklabels=dataset.target_names
    )

    plt.title(f"{name} - Confusion Matrix")

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = (
        "results/"
        + name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(filename)

    plt.show()

    plt.close()


# ==========================================================
# PART 5 - FINAL ANALYSIS
# ==========================================================

print("\n========================================")
print("PART 5 - FINAL ANALYSIS")
print("========================================")

# Highest Precision
highest_precision = results_df.loc[
    results_df["Precision"].idxmax()
]

# Highest Recall
highest_recall = results_df.loc[
    results_df["Recall"].idxmax()
]

# Highest F1-Score
highest_f1 = results_df.loc[
    results_df["F1-Score"].idxmax()
]

# Most False Positives
most_fp = results_df.loc[
    results_df["False Positives"].idxmax()
]

# Most False Negatives
most_fn = results_df.loc[
    results_df["False Negatives"].idxmax()
]

# Recommended model based on highest F1-Score
recommended_model = highest_f1["Model"]

analysis = f"""
FINAL CLASSIFICATION PERFORMANCE ANALYSIS

1. Highest Precision:
   {highest_precision['Model']}
   Score: {highest_precision['Precision']:.4f}

2. Highest Recall:
   {highest_recall['Model']}
   Score: {highest_recall['Recall']:.4f}

3. Highest F1-Score:
   {highest_f1['Model']}
   Score: {highest_f1['F1-Score']:.4f}

4. Most False Positives:
   {most_fp['Model']}
   Count: {int(most_fp['False Positives'])}

5. Most False Negatives:
   {most_fn['Model']}
   Count: {int(most_fn['False Negatives'])}

6. Recommended Model:
   {recommended_model}

Reason:
   This model achieved the highest F1-Score,
   providing the best balance between Precision
   and Recall among the four tested models.
"""

print(analysis)

# Save final analysis
with open(
    "results/final_analysis.txt",
    "w"
) as file:

    file.write(analysis)


print("\n========================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("========================================")

print("\nAll charts, comparison tables and analysis")
print("reports have been saved inside the results folder.")