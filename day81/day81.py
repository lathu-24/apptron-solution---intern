import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. CREATE SYNTHETIC CUSTOMER CHURN DATASET
# --------------------------------------------------

X, y = make_classification(
    n_samples=2000,
    n_features=6,
    n_informative=5,
    n_redundant=1,
    n_classes=2,
    weights=[0.75, 0.25],
    class_sep=1.0,
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=[
        "Tenure",
        "Monthly_Charges",
        "Support_Calls",
        "Internet_Usage",
        "Contract_Length",
        "Payment_Delay"
    ]
)

df["Churn"] = y

print("CUSTOMER CHURN DATASET")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nChurn Distribution:")
print(df["Churn"].value_counts())


# --------------------------------------------------
# 2. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop("Churn", axis=1)
y = df["Churn"]


# --------------------------------------------------
# 3. SPLIT DATASET INTO TRAINING AND TESTING
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# --------------------------------------------------
# 4. TRAIN LOGISTIC REGRESSION MODEL
# --------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")


# --------------------------------------------------
# 5. GENERATE PREDICTED PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

print("\nFirst 10 Churn Probabilities:")
print(probabilities[:10])


# --------------------------------------------------
# 6. DEFINE CLASSIFICATION THRESHOLDS
# --------------------------------------------------

thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

results = []


# --------------------------------------------------
# 7. EVALUATE EACH THRESHOLD
# --------------------------------------------------

for threshold in thresholds:

    # Generate predictions using threshold
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Calculate evaluation metrics
    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    # Store results
    results.append({
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    # Display confusion matrix
    print("\n" + "=" * 50)
    print(f"CONFUSION MATRIX - THRESHOLD {threshold}")
    print("=" * 50)

    print(cm)

    print("\nTrue Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nPrecision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))


# --------------------------------------------------
# 8. CREATE THRESHOLD COMPARISON TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("THRESHOLD COMPARISON TABLE")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "threshold_comparison.csv",
    index=False
)


# --------------------------------------------------
# 9. VISUALISE FALSE POSITIVES AND FALSE NEGATIVES
# --------------------------------------------------

sns.set_theme(style="whitegrid")

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["FP"],
    marker="o",
    linewidth=2,
    label="False Positives"
)

plt.plot(
    results_df["Threshold"],
    results_df["FN"],
    marker="s",
    linewidth=2,
    label="False Negatives"
)

plt.title(
    "False Positives vs False Negatives",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Number of Errors")

plt.xticks(thresholds)
plt.legend()
plt.grid(True)

plt.savefig(
    "churn_error_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 10. VISUALISE PRECISION, RECALL AND F1-SCORE
# --------------------------------------------------

metrics_df = results_df[
    ["Threshold", "Precision", "Recall", "F1-Score"]
]

metrics_df = metrics_df.melt(
    id_vars="Threshold",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=metrics_df,
    x="Threshold",
    y="Score",
    hue="Metric",
    marker="o",
    linewidth=2
)

plt.title(
    "Performance Metrics at Different Thresholds",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Metric Score")

plt.xticks(thresholds)
plt.ylim(0, 1.05)
plt.grid(True)

plt.savefig(
    "churn_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 11. RECOMMEND A SUITABLE THRESHOLD
# --------------------------------------------------

best_index = results_df["F1-Score"].idxmax()

best_result = results_df.loc[best_index]

recommended_threshold = best_result["Threshold"]

print("\n" + "=" * 55)
print("FINAL THRESHOLD RECOMMENDATION")
print("=" * 55)

print("Recommended Threshold:", recommended_threshold)

print("Precision:", round(best_result["Precision"], 4))
print("Recall:", round(best_result["Recall"], 4))
print("F1-Score:", round(best_result["F1-Score"], 4))

print("\nREASON:")

print(
    "The recommended threshold provides the highest "
    "F1-Score among the five tested thresholds."
)

print(
    "It provides a balance between Precision and Recall "
    "based on the evaluation results."
)


# --------------------------------------------------
# 12. FINAL ANALYSIS REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("CUSTOMER CHURN ERROR ANALYSIS REPORT")
print("=" * 55)

print("""
1. Lower Thresholds:

Lower thresholds classify more customers as likely to churn.
This generally increases Recall but may also increase
False Positives.

2. Higher Thresholds:

Higher thresholds require stronger evidence before
classifying a customer as likely to churn.
This generally reduces False Positives but may increase
False Negatives.

3. False Positive:

A customer who would actually stay is incorrectly
predicted as likely to churn.

4. False Negative:

A customer who would actually leave is incorrectly
predicted as likely to stay.

5. Recommendation:

The selected threshold has the highest F1-Score,
providing a balance between Precision and Recall.
""")

print("\nAnalysis Completed Successfully!")
