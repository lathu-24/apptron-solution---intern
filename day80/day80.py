import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# --------------------------------------------------
# 1. CREATE STUDENT DATASET
# --------------------------------------------------

student_data = {
    "Student_ID": [f"S{i}" for i in range(1, 21)],

    # 1 = Pass, 0 = Fail
    "Actual": [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ],

    "Predicted": [
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
        1, 1, 1, 0, 1, 1, 0, 1, 1, 1
    ]
}

df = pd.DataFrame(student_data)

print("STUDENT CLASSIFICATION DATASET")
print(df.to_string(index=False))


# --------------------------------------------------
# 2. CALCULATE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    df["Actual"],
    df["Predicted"],
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX")
print(cm)


# --------------------------------------------------
# 3. CALCULATE CORRECT AND INCORRECT PREDICTIONS
# --------------------------------------------------

df["Result"] = df.apply(
    lambda row: "Correct"
    if row["Actual"] == row["Predicted"]
    else "Incorrect",
    axis=1
)

correct = (df["Result"] == "Correct").sum()
incorrect = (df["Result"] == "Incorrect").sum()

print("\nCONFUSION MATRIX SUMMARY")
print("True Negatives (TN):", tn)
print("False Positives (FP):", fp)
print("False Negatives (FN):", fn)
print("True Positives (TP):", tp)

print("\nPREDICTION SUMMARY")
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)


# --------------------------------------------------
# 4. CREATE VISUAL DASHBOARD
# --------------------------------------------------

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

fig.suptitle(
    "Student Classification Heatmap Dashboard",
    fontsize=18,
    fontweight="bold"
)


# --------------------------------------------------
# 5. CONFUSION MATRIX HEATMAP
# --------------------------------------------------

labels = [
    ["TN", "FP"],
    ["FN", "TP"]
]

annotations = [
    [f"TN\n{tn}", f"FP\n{fp}"],
    [f"FN\n{fn}", f"TP\n{tp}"]
]

sns.heatmap(
    cm,
    annot=annotations,
    fmt="",
    cmap="Blues",
    linewidths=2,
    linecolor="white",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"],
    cbar=True,
    ax=axes[0],
    annot_kws={"size": 14, "weight": "bold"}
)

axes[0].set_title(
    "Confusion Matrix",
    fontsize=14,
    fontweight="bold"
)

axes[0].set_xlabel("Predicted Result", fontsize=12)
axes[0].set_ylabel("Actual Result", fontsize=12)


# --------------------------------------------------
# 6. CORRECT VS INCORRECT BAR CHART
# --------------------------------------------------

prediction_summary = pd.DataFrame({
    "Prediction": ["Correct", "Incorrect"],
    "Count": [correct, incorrect]
})

sns.barplot(
    data=prediction_summary,
    x="Prediction",
    y="Count",
    hue="Prediction",
    palette=["seagreen", "tomato"],
    legend=False,
    ax=axes[1]
)

axes[1].set_title(
    "Correct vs Incorrect Predictions",
    fontsize=14,
    fontweight="bold"
)

axes[1].set_xlabel("Prediction Category", fontsize=12)
axes[1].set_ylabel("Number of Students", fontsize=12)

axes[1].bar_label(
    axes[1].containers[0],
    fontsize=12,
    fontweight="bold"
)


# --------------------------------------------------
# 7. DISPLAY INTERPRETATION
# --------------------------------------------------

interpretation = (
    f"Total Students: {len(df)}\n"
    f"Correct Predictions: {correct}\n"
    f"Incorrect Predictions: {incorrect}\n\n"
    f"TN: {tn} | FP: {fp}\n"
    f"FN: {fn} | TP: {tp}\n\n"
    "Interpretation:\n"
    "The model correctly classified most students.\n"
    f"It made {fp} false positive and {fn} false negative errors."
)

fig.text(
    0.5,
    0.02,
    interpretation,
    ha="center",
    fontsize=11,
    bbox=dict(
        boxstyle="round,pad=0.7",
        facecolor="aliceblue",
        edgecolor="gray"
    )
)

plt.tight_layout(rect=[0, 0.27, 1, 0.92])


# --------------------------------------------------
# 8. SAVE AND DISPLAY DASHBOARD
# --------------------------------------------------

plt.savefig(
    "student_classification_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 9. DISPLAY FINAL ANALYSIS
# --------------------------------------------------

print("\n" + "=" * 45)
print("STUDENT CLASSIFICATION ANALYSIS REPORT")
print("=" * 45)

print(f"Total Students: {len(df)}")
print(f"Correct Predictions: {correct}")
print(f"Incorrect Predictions: {incorrect}")

print("\nError Analysis:")

print(
    f"{fp} students who actually failed "
    "were incorrectly predicted as Pass."
)

print(
    f"{fn} students who actually passed "
    "were incorrectly predicted as Fail."
)

print("\nConclusion:")
print(
    "The classification system correctly predicted "
    f"{correct} out of {len(df)} student results."
)

print("\nDashboard generated successfully!")