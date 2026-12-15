import pandas as pd
from sklearn.metrics import confusion_matrix


# --------------------------------------------------
# 1. CREATE EMAIL SPAM DATASET
# --------------------------------------------------

email_data = {
    "Email_ID": [f"E{i}" for i in range(1, 21)],

    # 0 = Not Spam, 1 = Spam
    "Actual": [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ],

    "Predicted": [
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
        1, 1, 1, 0, 1, 1, 0, 1, 1, 1
    ]
}

email_df = pd.DataFrame(email_data)


# --------------------------------------------------
# 2. CREATE FRAUD DETECTION DATASET
# --------------------------------------------------

fraud_data = {
    "Transaction_ID": [f"T{i}" for i in range(1, 21)],

    # 0 = Genuine, 1 = Fraud
    "Actual": [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ],

    "Predicted": [
        0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
        1, 1, 0, 1, 1, 0, 1, 1, 0, 1
    ]
}

fraud_df = pd.DataFrame(fraud_data)


# --------------------------------------------------
# 3. ANALYSE CLASSIFICATION ERRORS
# --------------------------------------------------

def analyse_errors(dataset, application_name, id_column):

    print("\n" + "=" * 55)
    print(application_name.upper() + " ERROR ANALYSIS")
    print("=" * 55)

    # Calculate confusion matrix
    cm = confusion_matrix(
        dataset["Actual"],
        dataset["Predicted"],
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Values:")
    print("True Negatives  (TN):", tn)
    print("False Positives (FP):", fp)
    print("False Negatives (FN):", fn)
    print("True Positives  (TP):", tp)

    # Identify False Positives
    false_positives = dataset[
        (dataset["Actual"] == 0) &
        (dataset["Predicted"] == 1)
    ]

    # Identify False Negatives
    false_negatives = dataset[
        (dataset["Actual"] == 1) &
        (dataset["Predicted"] == 0)
    ]

    print("\nFalse Positive Records:")
    if false_positives.empty:
        print("No False Positives found.")
    else:
        print(false_positives.to_string(index=False))

    print("\nFalse Negative Records:")
    if false_negatives.empty:
        print("No False Negatives found.")
    else:
        print(false_negatives.to_string(index=False))

    print("\nTotal False Positives:", fp)
    print("Total False Negatives:", fn)

    return {
        "Application": application_name,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    }


# --------------------------------------------------
# 4. ANALYSE BOTH APPLICATIONS
# --------------------------------------------------

email_results = analyse_errors(
    email_df,
    "Email Spam Detection",
    "Email_ID"
)

fraud_results = analyse_errors(
    fraud_df,
    "Fraud Detection",
    "Transaction_ID"
)


# --------------------------------------------------
# 5. COMPARE BOTH APPLICATIONS
# --------------------------------------------------

comparison_df = pd.DataFrame([
    email_results,
    fraud_results
])

print("\n" + "=" * 55)
print("APPLICATION COMPARISON")
print("=" * 55)

print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 6. APPLICATION-BASED ERROR ANALYSIS REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("ERROR ANALYSIS REPORT")
print("=" * 55)

print("\n1. EMAIL SPAM DETECTION")

print("""
False Positive:
A genuine email is incorrectly classified as spam.
This may cause users to miss important emails.

False Negative:
A spam email is incorrectly classified as genuine.
This may expose users to unwanted messages,
phishing attempts and suspicious links.

Important Recommendations:
1. Improve the spam classification model using
   more diverse and accurately labelled email data.
2. Regularly review incorrectly classified emails
   and retrain the model to reduce classification errors.
""")

print("\n2. FRAUD DETECTION")

print("""
False Positive:
A genuine transaction is incorrectly classified as fraud.
This may block legitimate customers from making payments.

False Negative:
A fraudulent transaction is incorrectly classified as genuine.
This may allow fraudulent transactions to go through
and cause financial losses.

Important Recommendations:
1. Improve fraud detection using more historical fraud
   examples and regularly updated transaction data.
2. Apply additional verification for suspicious transactions
   to reduce undetected fraudulent activities.
""")

print("\nAnalysis completed successfully!")