# =====================================================
# Day 67 - Email Spam Precision Analyzer
# Spam Detection Precision Analyzer
# =====================================================

import pandas as pd

from sklearn.metrics import precision_score


# -----------------------------------------------------
# 1. Create Actual Email Labels
# -----------------------------------------------------

# 1 = Spam
# 0 = Not Spam

actual_labels = [
    1, 0, 1, 1, 0,
    1, 0, 1, 0, 1,
    0, 1, 0, 1, 1,
    0, 0, 1, 1, 0
]


# -----------------------------------------------------
# 2. Create Predicted Email Labels
# -----------------------------------------------------

predicted_labels = [
    1, 0, 1, 0, 0,
    1, 1, 1, 0, 1,
    0, 1, 0, 1, 0,
    0, 1, 1, 1, 0
]


print("=" * 55)
print("EMAIL SPAM PRECISION ANALYZER")
print("=" * 55)


# -----------------------------------------------------
# 3. Display Actual and Predicted Labels
# -----------------------------------------------------

print("\nActual Email Labels:")
print(actual_labels)

print("\nPredicted Email Labels:")
print(predicted_labels)


# -----------------------------------------------------
# 4. Create Email Dataset
# -----------------------------------------------------

email_df = pd.DataFrame({
    "Email ID": range(1, len(actual_labels) + 1),
    "Actual Label": actual_labels,
    "Predicted Label": predicted_labels
})

email_df["Actual Status"] = email_df["Actual Label"].map({
    1: "Spam",
    0: "Not Spam"
})

email_df["Predicted Status"] = email_df["Predicted Label"].map({
    1: "Spam",
    0: "Not Spam"
})

print("\n========== EMAIL PREDICTION DETAILS ==========")

print(email_df.to_string(index=False))


# -----------------------------------------------------
# 5. Calculate TP and FP Manually
# -----------------------------------------------------

TP = 0
FP = 0

for actual, predicted in zip(actual_labels, predicted_labels):

    if actual == 1 and predicted == 1:
        TP += 1

    elif actual == 0 and predicted == 1:
        FP += 1


print("\n========== TP AND FP ANALYSIS ==========")

print("True Positive (TP):", TP)

print("False Positive (FP):", FP)


# -----------------------------------------------------
# 6. Calculate Precision Manually
# -----------------------------------------------------

if TP + FP > 0:

    manual_precision = TP / (TP + FP)

else:

    manual_precision = 0


manual_percentage = manual_precision * 100


print("\n========== MANUAL PRECISION ==========")

print("Formula: TP / (TP + FP)")

print(f"Calculation: {TP} / ({TP} + {FP})")

print("Manual Precision:", round(manual_precision, 4))

print("Manual Precision Percentage:",
      round(manual_percentage, 2), "%")


# -----------------------------------------------------
# 7. Calculate Precision Using Scikit-learn
# -----------------------------------------------------

sklearn_precision = precision_score(
    actual_labels,
    predicted_labels,
    pos_label=1,
    zero_division=0
)

sklearn_percentage = sklearn_precision * 100


print("\n========== SCIKIT-LEARN PRECISION ==========")

print("Precision Score:", round(sklearn_precision, 4))

print("Precision Percentage:",
      round(sklearn_percentage, 2), "%")


# -----------------------------------------------------
# 8. Compare Both Results
# -----------------------------------------------------

print("\n========== PRECISION COMPARISON ==========")

comparison_df = pd.DataFrame({
    "Method": [
        "Manual Calculation",
        "Scikit-learn"
    ],
    "Precision": [
        manual_precision,
        sklearn_precision
    ],
    "Precision (%)": [
        manual_percentage,
        sklearn_percentage
    ]
})

print(comparison_df.round(4).to_string(index=False))


# -----------------------------------------------------
# 9. Verify Results
# -----------------------------------------------------

if abs(manual_precision - sklearn_precision) < 0.000001:

    print("\nBoth precision calculations match!")

else:

    print("\nPrecision calculations do not match!")


# -----------------------------------------------------
# 10. Save Results
# -----------------------------------------------------

comparison_df.to_csv(
    "day67_precision_comparison.csv",
    index=False
)

email_df.to_csv(
    "day67_email_predictions.csv",
    index=False
)

print("\nResults saved successfully!")


# -----------------------------------------------------
# 11. Explain Results
# -----------------------------------------------------

print("\n========== RESULT EXPLANATION ==========")

print(f"""
The spam detection system predicted {TP + FP} emails as spam.

Out of these predicted spam emails:

{TP} emails were actually spam.
{FP} emails were not spam.

Precision measures how many emails predicted as spam
were actually spam.

The model achieved a precision of
{manual_percentage:.2f}%.

A higher precision means fewer legitimate emails
are incorrectly classified as spam.
""")

print("Spam Precision Analysis Completed Successfully!")