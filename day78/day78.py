# =====================================================
# DAY 78 - STUDENT RESULT CONFUSION MATRIX ANALYZER
# =====================================================

import pandas as pd
from sklearn.metrics import confusion_matrix

# -----------------------------------------------------
# 1. Create Actual and Predicted Student Results
# -----------------------------------------------------

# 1 = Pass
# 0 = Fail

data = {
    "Student_ID": range(1, 21),

    "Actual_Result": [
        1, 0, 1, 1, 0,
        1, 0, 1, 0, 0,
        1, 1, 0, 1, 0,
        1, 0, 0, 1, 0
    ],

    "Predicted_Result": [
        1, 0, 0, 1, 0,
        1, 1, 1, 0, 1,
        1, 0, 0, 1, 0,
        1, 0, 1, 1, 0
    ]
}

df = pd.DataFrame(data)

print("\nSTUDENT RESULT DATASET")
print(df)


# -----------------------------------------------------
# 2. Extract Actual and Predicted Results
# -----------------------------------------------------

y_true = df["Actual_Result"]
y_pred = df["Predicted_Result"]


# -----------------------------------------------------
# 3. Generate Confusion Matrix
# -----------------------------------------------------

cm = confusion_matrix(y_true, y_pred)

print("\nCONFUSION MATRIX")
print(cm)


# -----------------------------------------------------
# 4. Identify TP, TN, FP and FN
# -----------------------------------------------------

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX VALUES")

print("True Positives (TP):", tp)
print("True Negatives (TN):", tn)
print("False Positives (FP):", fp)
print("False Negatives (FN):", fn)


# -----------------------------------------------------
# 5. Calculate Correct and Incorrect Predictions
# -----------------------------------------------------

correct_predictions = tp + tn

incorrect_predictions = fp + fn

print("\nPREDICTION SUMMARY")

print("Total Correct Predictions:", correct_predictions)

print("Total Incorrect Predictions:", incorrect_predictions)


# -----------------------------------------------------
# 6. Create Confusion Matrix DataFrame
# -----------------------------------------------------

confusion_df = pd.DataFrame(
    cm,
    index=["Actual Fail", "Actual Pass"],
    columns=["Predicted Fail", "Predicted Pass"]
)

print("\nCONFUSION MATRIX TABLE")
print(confusion_df)


# -----------------------------------------------------
# 7. Interpretation Report
# -----------------------------------------------------

print("\nINTERPRETATION REPORT")

print(f"""
1. True Positive (TP): {tp}
   Students who actually passed and were correctly
   predicted as Pass.

2. True Negative (TN): {tn}
   Students who actually failed and were correctly
   predicted as Fail.

3. False Positive (FP): {fp}
   Students who actually failed but were incorrectly
   predicted as Pass.

4. False Negative (FN): {fn}
   Students who actually passed but were incorrectly
   predicted as Fail.

Total Correct Predictions: {correct_predictions}

Total Incorrect Predictions: {incorrect_predictions}
""")

print("DAY 78 TASK COMPLETED SUCCESSFULLY!")