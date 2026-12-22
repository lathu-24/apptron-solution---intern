import pandas as pd
import numpy as np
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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==================================================
# 1. LOAD DATASET
# ==================================================

print("=" * 60)
print("DAY 82 - COMPLETE MODEL ERROR ANALYSIS SYSTEM")
print("=" * 60)

data = load_breast_cancer()

# Create DataFrame
df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

# Reverse target labels:
# 0 = Benign
# 1 = Malignant

df["Target"] = (data.target == 0).astype(int)

print("\nDATASET INFORMATION")

print("Total Records:", df.shape[0])
print("Total Features:", df.shape[1] - 1)

print("\nFirst Five Records:")
print(df.head())


# ==================================================
# 2. EXPLORE AND CLEAN DATA
# ==================================================

print("\n" + "=" * 60)
print("DATA EXPLORATION AND CLEANING")
print("=" * 60)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records if available
df = df.drop_duplicates()

# Handle missing values if available
df = df.fillna(df.median(numeric_only=True))

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nClass Distribution:")
print(df["Target"].value_counts())


# ==================================================
# 3. SEPARATE FEATURES AND TARGET
# ==================================================

X = df.drop("Target", axis=1)

y = df["Target"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# ==================================================
# 4. SPLIT TRAINING AND TESTING DATA
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING INFORMATION")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==================================================
# 5. DEFINE FOUR CLASSIFICATION MODELS
# ==================================================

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


# ==================================================
# 6. TRAIN MODELS AND GENERATE PREDICTIONS
# ==================================================

predictions = {}

results = {}

error_records = {}

print("\n" + "=" * 60)
print("MODEL TRAINING AND PREDICTION")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(f"{name} trained successfully!")


# ==================================================
# 7. CONFUSION MATRIX AND ERROR ANALYSIS
# ==================================================

sns.set_theme(style="whitegrid")

for name, y_pred in predictions.items():

    print("\n" + "=" * 60)
    print(name.upper(), "ERROR ANALYSIS")
    print("=" * 60)

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Store results
    results[name] = {

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,

        "Correct": tn + tp,
        "Incorrect": fp + fn
    }

    # Identify incorrect predictions
    error_mask = y_test.to_numpy() != y_pred

    incorrect_records = X_test.loc[error_mask].copy()

    incorrect_records["Actual"] = y_test.loc[
        error_mask
    ].values

    incorrect_records["Predicted"] = y_pred[
        error_mask
    ]

    incorrect_records["Error_Type"] = np.where(
        incorrect_records["Actual"]
        != incorrect_records["Predicted"],

        np.where(
            incorrect_records["Actual"] == 0,
            "False Positive",
            "False Negative"
        ),

        "Correct"
    )

    error_records[name] = incorrect_records

    # Display confusion matrix
    print("\nConfusion Matrix:")
    print(cm)

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))

    # Display classification report
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Benign", "Malignant"],
            zero_division=0
        )
    )

    # Save incorrect predictions
    incorrect_records.to_csv(
        name.lower().replace(" ", "_")
        + "_incorrect_predictions.csv",
        index=False
    )

    # Save confusion matrix heatmap
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=1,
        linecolor="white",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"]
    )

    plt.title(
        name + " - Confusion Matrix",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        name.lower().replace(" ", "_")
        + "_confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 8. CREATE MODEL COMPARISON DATAFRAME
# ==================================================

results_df = pd.DataFrame(results).T

print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(results_df.round(4).to_string())

# Save comparison table
results_df.to_csv(
    "model_comparison.csv"
)


# ==================================================
# 9. FALSE POSITIVE COMPARISON CHART
# ==================================================

plt.figure(figsize=(9, 5))

sns.barplot(
    x=results_df.index,
    y=results_df["FP"],
    hue=results_df.index,
    palette="Reds",
    legend=False
)

plt.title(
    "False Positive Comparison",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Classification Models")
plt.ylabel("Number of False Positives")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "false_positive_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 10. FALSE NEGATIVE COMPARISON CHART
# ==================================================

plt.figure(figsize=(9, 5))

sns.barplot(
    x=results_df.index,
    y=results_df["FN"],
    hue=results_df.index,
    palette="Oranges",
    legend=False
)

plt.title(
    "False Negative Comparison",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Classification Models")
plt.ylabel("Number of False Negatives")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "false_negative_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 11. MODEL PERFORMANCE COMPARISON CHART
# ==================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

metrics_df = results_df[metrics]

metrics_df.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

plt.title(
    "Classification Model Performance Comparison",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Classification Models")
plt.ylabel("Performance Score")

plt.xticks(rotation=15)

plt.ylim(0, 1.05)

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    "model_performance_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 12. IDENTIFY THE BEST AND WORST RESULTS
# ==================================================

print("\n" + "=" * 60)
print("MODEL ERROR COMPARISON")
print("=" * 60)

print(
    "Highest TP:",
    results_df["TP"].idxmax(),
    "-",
    results_df["TP"].max()
)

print(
    "Highest TN:",
    results_df["TN"].idxmax(),
    "-",
    results_df["TN"].max()
)

print(
    "Most False Positives:",
    results_df["FP"].idxmax(),
    "-",
    results_df["FP"].max()
)

print(
    "Most False Negatives:",
    results_df["FN"].idxmax(),
    "-",
    results_df["FN"].max()
)

print(
    "Highest Correct Predictions:",
    results_df["Correct"].idxmax(),
    "-",
    results_df["Correct"].max()
)

print(
    "Highest Precision:",
    results_df["Precision"].idxmax()
)

print(
    "Highest Recall:",
    results_df["Recall"].idxmax()
)

print(
    "Highest F1-Score:",
    results_df["F1-Score"].idxmax()
)


# ==================================================
# 13. FINAL MODEL RECOMMENDATION
# ==================================================

# Select the model with the highest F1-Score
best_model_name = results_df["F1-Score"].idxmax()

best_model = results_df.loc[best_model_name]

print("\n" + "=" * 60)
print("FINAL MODEL RECOMMENDATION")
print("=" * 60)

print("Recommended Model:", best_model_name)

print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1-Score:", round(best_model["F1-Score"], 4))

print("\nReason:")

print(
    "This model achieved the highest F1-Score "
    "among the four evaluated models."
)

print(
    "It provides a useful balance between Precision "
    "and Recall on the test dataset."
)


# ==================================================
# 14. GENERATE FINAL ANALYSIS REPORT
# ==================================================

report = []

report.append("DAY 82 - MODEL ERROR INTERPRETATION REPORT")
report.append("=" * 60)

report.append("\nDATASET INFORMATION")
report.append(f"Total Records: {len(df)}")
report.append(f"Total Features: {X.shape[1]}")
report.append(f"Training Records: {len(X_train)}")
report.append(f"Testing Records: {len(X_test)}")

report.append("\nMODEL PERFORMANCE COMPARISON")
report.append(results_df.round(4).to_string())

report.append("\nMODEL ERROR ANALYSIS")

for name, row in results_df.iterrows():

    report.append(f"\n{name}")

    report.append(f"True Positives: {row['TP']}")
    report.append(f"True Negatives: {row['TN']}")
    report.append(f"False Positives: {row['FP']}")
    report.append(f"False Negatives: {row['FN']}")

    report.append(
        f"Accuracy: {row['Accuracy']:.4f}"
    )

    report.append(
        f"Precision: {row['Precision']:.4f}"
    )

    report.append(
        f"Recall: {row['Recall']:.4f}"
    )

    report.append(
        f"F1-Score: {row['F1-Score']:.4f}"
    )

report.append("\nPOSSIBLE REASONS FOR MODEL ERRORS")

report.append("""
1. Similar patterns between benign and malignant cases.
2. Different models learn different decision boundaries.
3. Some records may have measurements that are difficult
   to distinguish between the two classes.
4. Model complexity and parameter settings may affect
   classification performance.
""")

report.append("\nRECOMMENDATIONS")

report.append("""
1. Test different model parameters to improve performance.
2. Examine incorrectly classified records to understand
   common prediction problems.
3. Evaluate class-specific recall, especially malignant
   cases, before making medical-related decisions.
4. Use cross-validation to check model stability.
5. Validate performance on independent external data
   before considering real-world applications.
""")

report.append("\nFINAL RECOMMENDATION")

report.append(
    f"Based on the highest F1-Score, "
    f"{best_model_name} is the selected model "
    "for this comparison."
)

report.append(
    "However, False Negatives should also be considered "
    "carefully because missing a malignant case can "
    "have serious consequences."
)

with open(
    "final_analysis_report.txt",
    "w"
) as file:

    file.write("\n".join(report))


# ==================================================
# 15. FINAL OUTPUT
# ==================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated Files:")

print("1. model_comparison.csv")
print("2. false_positive_comparison.png")
print("3. false_negative_comparison.png")
print("4. model_performance_comparison.png")

print("5. final_analysis_report.txt")

print("6. Four confusion matrix heatmaps")

print("7. Four incorrect prediction CSV files")