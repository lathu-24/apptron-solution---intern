# =====================================================
# Day 68 - Customer Churn Recall Analyzer
# Customer Churn Detection Analyzer
# =====================================================

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score


# -----------------------------------------------------
# 1. Create Actual Customer Churn Labels
# -----------------------------------------------------

# 1 = Customer Left
# 0 = Customer Stayed

actual_churn = [
    1, 0, 1, 1, 0,
    1, 0, 1, 1, 0,
    1, 0, 1, 1, 0,
    1, 0, 1, 0, 1
]


# -----------------------------------------------------
# 2. Create Predicted Churn Labels
# -----------------------------------------------------

predicted_churn = [
    1, 0, 1, 0, 0,
    1, 0, 1, 0, 0,
    1, 1, 1, 1, 0,
    1, 0, 1, 0, 0
]


print("=" * 55)
print("CUSTOMER CHURN RECALL ANALYZER")
print("=" * 55)


# -----------------------------------------------------
# 3. Display Actual and Predicted Labels
# -----------------------------------------------------

print("\nActual Churn Labels:")
print(actual_churn)

print("\nPredicted Churn Labels:")
print(predicted_churn)


# -----------------------------------------------------
# 4. Create Customer Dataset
# -----------------------------------------------------

customer_df = pd.DataFrame({
    "Customer ID": range(1, len(actual_churn) + 1),
    "Actual Churn": actual_churn,
    "Predicted Churn": predicted_churn
})

customer_df["Actual Status"] = customer_df["Actual Churn"].map({
    1: "Left",
    0: "Stayed"
})

customer_df["Predicted Status"] = customer_df["Predicted Churn"].map({
    1: "Left",
    0: "Stayed"
})

print("\n========== CUSTOMER CHURN DETAILS ==========")

print(customer_df.to_string(index=False))


# -----------------------------------------------------
# 5. Calculate TP and FN Manually
# -----------------------------------------------------

TP = 0
FN = 0

for actual, predicted in zip(actual_churn, predicted_churn):

    if actual == 1 and predicted == 1:
        TP += 1

    elif actual == 1 and predicted == 0:
        FN += 1


print("\n========== TP AND FN ANALYSIS ==========")

print("True Positive (TP):", TP)

print("False Negative (FN):", FN)


# -----------------------------------------------------
# 6. Calculate Recall Manually
# -----------------------------------------------------

if TP + FN > 0:

    manual_recall = TP / (TP + FN)

else:

    manual_recall = 0


manual_percentage = manual_recall * 100


print("\n========== MANUAL RECALL ==========")

print("Formula: TP / (TP + FN)")

print(f"Calculation: {TP} / ({TP} + {FN})")

print("Manual Recall:", round(manual_recall, 4))

print("Manual Recall Percentage:",
      round(manual_percentage, 2), "%")


# -----------------------------------------------------
# 7. Calculate Recall Using Scikit-learn
# -----------------------------------------------------

sklearn_recall = recall_score(
    actual_churn,
    predicted_churn,
    pos_label=1,
    zero_division=0
)

sklearn_percentage = sklearn_recall * 100


print("\n========== SCIKIT-LEARN RECALL ==========")

print("Recall Score:", round(sklearn_recall, 4))

print("Recall Percentage:",
      round(sklearn_percentage, 2), "%")


# -----------------------------------------------------
# 8. Compare Both Results
# -----------------------------------------------------

comparison_df = pd.DataFrame({
    "Method": [
        "Manual Calculation",
        "Scikit-learn"
    ],
    "Recall": [
        manual_recall,
        sklearn_recall
    ],
    "Recall (%)": [
        manual_percentage,
        sklearn_percentage
    ]
})

print("\n========== RECALL COMPARISON ==========")

print(comparison_df.round(4).to_string(index=False))


# -----------------------------------------------------
# 9. Verify Both Results
# -----------------------------------------------------

if abs(manual_recall - sklearn_recall) < 0.000001:

    print("\nBoth recall calculations match!")

else:

    print("\nRecall calculations do not match!")


# -----------------------------------------------------
# 10. Save Results
# -----------------------------------------------------

customer_df.to_csv(
    "day68_customer_churn_results.csv",
    index=False
)

comparison_df.to_csv(
    "day68_recall_comparison.csv",
    index=False
)

print("\nResults saved successfully!")


# -----------------------------------------------------
# 11. Result Explanation
# -----------------------------------------------------

total_actual_churn = TP + FN

print("\n========== RESULT EXPLANATION ==========")

print("Total Customers:", len(actual_churn))

print("Customers Who Actually Left:", total_actual_churn)

print("Customers Correctly Identified:", TP)

print("Customers Missed by the Model:", FN)

print(f"\nThe model identified {TP} out of "
      f"{total_actual_churn} customers who actually left.")

print(f"Recall: {manual_percentage:.2f}%")

print("""
Why are False Negatives important?

A False Negative occurs when a customer actually leaves,
but the model predicts that the customer will stay.

This is important because the company may fail to identify
customers who are at risk of leaving.

As a result, the company may lose opportunities to contact
those customers and offer retention services.
""")

print("Customer Churn Recall Analysis Completed Successfully!")