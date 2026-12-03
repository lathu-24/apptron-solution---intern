# =====================================================
# Day 66 - Confusion Matrix Analyzer
# Student Pass/Fail Prediction Analyzer
# =====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


# -----------------------------------------------------
# 1. Create Actual and Predicted Student Results
# -----------------------------------------------------

# 1 = Pass
# 0 = Fail

actual_results = np.array([
    1, 0, 1, 1, 0,
    1, 0, 1, 0, 1,
    1, 0, 1, 0, 1,
    0, 1, 1, 0, 1
])

predicted_results = np.array([
    1, 0, 1, 0, 0,
    1, 1, 1, 0, 1,
    0, 0, 1, 0, 1,
    0, 1, 0, 0, 1
])

print("=" * 50)
print("STUDENT PASS/FAIL PREDICTION ANALYZER")
print("=" * 50)

print("\nActual Results:")
print(actual_results)

print("\nPredicted Results:")
print(predicted_results)


# -----------------------------------------------------
# 2. Create Student Results DataFrame
# -----------------------------------------------------

student_df = pd.DataFrame({
    "Student ID": range(1, len(actual_results) + 1),
    "Actual Result": actual_results,
    "Predicted Result": predicted_results
})

student_df["Actual Status"] = student_df["Actual Result"].map({
    1: "Pass",
    0: "Fail"
})

student_df["Predicted Status"] = student_df["Predicted Result"].map({
    1: "Pass",
    0: "Fail"
})

student_df["Prediction Status"] = np.where(
    student_df["Actual Result"] == student_df["Predicted Result"],
    "Correct",
    "Incorrect"
)

print("\n========== STUDENT PREDICTION DETAILS ==========")

print(student_df.to_string(index=False))


# -----------------------------------------------------
# 3. Calculate Confusion Matrix
# -----------------------------------------------------

cm = confusion_matrix(
    actual_results,
    predicted_results,
    labels=[0, 1]
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)


# -----------------------------------------------------
# 4. Identify TP, TN, FP, FN
# -----------------------------------------------------

tn, fp, fn, tp = cm.ravel()

print("\n========== CONFUSION MATRIX ANALYSIS ==========")

print("True Positive (TP):", tp)
print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)


# -----------------------------------------------------
# 5. Calculate Correct and Incorrect Predictions
# -----------------------------------------------------

correct_predictions = tp + tn

incorrect_predictions = fp + fn

total_students = len(actual_results)

print("\n========== PREDICTION SUMMARY ==========")

print("Total Students:", total_students)

print("Correct Predictions:", correct_predictions)

print("Incorrect Predictions:", incorrect_predictions)

print(
    "Correct Prediction Percentage:",
    round(correct_predictions / total_students * 100, 2),
    "%"
)


# -----------------------------------------------------
# 6. Display Confusion Matrix Heatmap
# -----------------------------------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.title("Student Pass/Fail Confusion Matrix")

plt.xlabel("Predicted Result")

plt.ylabel("Actual Result")

plt.tight_layout()

plt.savefig("confusion_matrix_heatmap.png")

plt.show()


# -----------------------------------------------------
# 7. Save Results
# -----------------------------------------------------

student_df.to_csv(
    "student_prediction_results.csv",
    index=False
)

print("\nResults saved successfully!")

print("1. confusion_matrix_heatmap.png")
print("2. student_prediction_results.csv")


# -----------------------------------------------------
# 8. Explanation
# -----------------------------------------------------

print("\n========== RESULT EXPLANATION ==========")

print(
    f"The model correctly predicted {tp} students who passed."
)

print(
    f"The model correctly predicted {tn} students who failed."
)

print(
    f"The model incorrectly predicted {fp} failed students as passed."
)

print(
    f"The model incorrectly predicted {fn} passed students as failed."
)

print(
    f"\nOverall, the model made {correct_predictions} "
    f"correct predictions and {incorrect_predictions} "
    f"incorrect predictions out of {total_students} students."
)

print("\nConfusion Matrix Analysis Completed Successfully!")