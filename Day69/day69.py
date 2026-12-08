# Day 69 - Customer Purchase Prediction Metrics Analyzer

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. Create Customer Purchase Prediction Dataset
# --------------------------------------------------

data = {
    "Customer_ID": range(1, 21),

    # 1 = Purchased, 0 = Not Purchased
    "Actual": [
        1, 0, 1, 1, 0,
        1, 0, 1, 0, 1,
        1, 0, 1, 0, 0,
        1, 0, 1, 0, 1
    ],

    "Predicted": [
        1, 0, 1, 0, 0,
        1, 1, 1, 0, 1,
        0, 0, 1, 1, 0,
        1, 0, 1, 0, 0
    ]
}

df = pd.DataFrame(data)

print("\nCUSTOMER PURCHASE PREDICTION DATASET")
print(df)


# --------------------------------------------------
# 2. Extract Actual and Predicted Labels
# --------------------------------------------------

y_true = df["Actual"]
y_pred = df["Predicted"]


# --------------------------------------------------
# 3. Calculate Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_true, y_pred)

print("\nCONFUSION MATRIX")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix Details:")
print("True Positives (TP):", tp)
print("True Negatives (TN):", tn)
print("False Positives (FP):", fp)
print("False Negatives (FN):", fn)


# --------------------------------------------------
# 4. Calculate Precision
# --------------------------------------------------

precision = precision_score(y_true, y_pred)

print("\nPrecision Score:", round(precision, 4))


# --------------------------------------------------
# 5. Calculate Recall
# --------------------------------------------------

recall = recall_score(y_true, y_pred)

print("Recall Score:", round(recall, 4))


# --------------------------------------------------
# 6. Calculate F1-Score
# --------------------------------------------------

f1 = f1_score(y_true, y_pred)

print("F1-Score:", round(f1, 4))


# --------------------------------------------------
# 7. Calculate F1-Score Manually
# --------------------------------------------------

manual_f1 = (2 * precision * recall) / (precision + recall)

print("\nManual F1-Score:", round(manual_f1, 4))


# --------------------------------------------------
# 8. Create Metrics Comparison DataFrame
# --------------------------------------------------

metrics_df = pd.DataFrame({
    "Metric": ["Precision", "Recall", "F1-Score"],
    "Score": [precision, recall, f1]
})

print("\nMETRICS COMPARISON TABLE")
print(metrics_df)


# --------------------------------------------------
# 9. Create Bar Chart
# --------------------------------------------------

plt.figure(figsize=(8, 5))

bars = plt.bar(
    metrics_df["Metric"],
    metrics_df["Score"]
)

plt.title("Customer Purchase Prediction - Metrics Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)

# Display values above bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.02,
        f"{height:.2f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig("metrics_comparison.png")

plt.show()


# --------------------------------------------------
# 10. Conclusion
# --------------------------------------------------

print("\nCONCLUSION")

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-Score:", round(f1, 4))

print(
    "\nF1-Score is useful because it balances "
    "Precision and Recall."
)

print(
    "It provides a balanced evaluation of how well "
    "the model identifies customers who are likely to purchase."
)