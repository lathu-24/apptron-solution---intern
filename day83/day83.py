import pandas as pd
import numpy as np


# ==================================================
# 1. CREATE SYNTHETIC STUDENT DATASET
# ==================================================

print("=" * 55)
print("STUDENT PERFORMANCE PREDICTION SYSTEM")
print("=" * 55)

# Set random seed for reproducible results
np.random.seed(42)

# Number of student records
number_of_students = 1000


# Generate student information

student_age = np.random.randint(
    17, 26, number_of_students
)

study_hours = np.round(
    np.random.uniform(0.5, 10, number_of_students),
    1
)

attendance_percentage = np.round(
    np.random.uniform(40, 100, number_of_students),
    1
)

assignment_marks = np.round(
    np.random.uniform(20, 100, number_of_students),
    1
)

previous_exam_marks = np.round(
    np.random.uniform(10, 100, number_of_students),
    1
)


# ==================================================
# 2. GENERATE FINAL PASS/FAIL RESULT
# ==================================================

# Calculate performance score using academic features

performance_score = (
    study_hours * 3
    + attendance_percentage * 0.20
    + assignment_marks * 0.25
    + previous_exam_marks * 0.35
    + np.random.normal(0, 5, number_of_students)
)

# 1 = Pass, 0 = Fail
final_result = (
    performance_score >= 50
).astype(int)


# ==================================================
# 3. CREATE DATAFRAME
# ==================================================

student_data = {

    "Student_Age": student_age,

    "Study_Hours": study_hours,

    "Attendance_Percentage": attendance_percentage,

    "Assignment_Marks": assignment_marks,

    "Previous_Exam_Marks": previous_exam_marks,

    "Final_Result": final_result
}

df = pd.DataFrame(student_data)


# ==================================================
# 4. SAVE DATASET AS CSV
# ==================================================

df.to_csv(
    "student_performance.csv",
    index=False
)

print("\nStudent dataset created successfully!")

print("File Name: student_performance.csv")

print("Total Student Records:", len(df))


# ==================================================
# 5. LOAD DATASET USING PANDAS
# ==================================================

df = pd.read_csv("student_performance.csv")

print("\n" + "=" * 55)
print("DATASET EXPLORATION")
print("=" * 55)


# ==================================================
# 6. DISPLAY FIRST 10 RECORDS
# ==================================================

print("\nFIRST 10 STUDENT RECORDS")

print(df.head(10))


# ==================================================
# 7. CHECK DATASET SHAPE
# ==================================================

print("\nDATASET SHAPE")

print("Rows:", df.shape[0])

print("Columns:", df.shape[1])


# ==================================================
# 8. DISPLAY COLUMN NAMES
# ==================================================

print("\nCOLUMN NAMES")

print(df.columns.tolist())


# ==================================================
# 9. CHECK DATA TYPES
# ==================================================

print("\nDATA TYPES")

print(df.dtypes)


# ==================================================
# 10. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ==================================================

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNUMERICAL COLUMNS")

print(numerical_columns)

print("\nCATEGORICAL COLUMNS")

print(categorical_columns)


# ==================================================
# 11. GENERATE SUMMARY STATISTICS
# ==================================================

print("\nSUMMARY STATISTICS")

print(df.describe())


# ==================================================
# 12. IDENTIFY TARGET COLUMN
# ==================================================

target_column = "Final_Result"

print("\nTARGET COLUMN")

print(target_column)

print("\nTARGET VALUE DISTRIBUTION")

print(df[target_column].value_counts())

print("\nTARGET VALUE MEANING")

print("1 = Pass")

print("0 = Fail")


# ==================================================
# 13. CHECK MISSING VALUES
# ==================================================

print("\nMISSING VALUE ANALYSIS")

print(df.isnull().sum())


# ==================================================
# 14. CHECK DUPLICATE RECORDS
# ==================================================

print("\nDUPLICATE RECORDS")

print(df.duplicated().sum())


# ==================================================
# 15. FINAL DATASET SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("DATASET EXPLORATION COMPLETED")
print("=" * 55)

print("Total Students:", len(df))

print("Total Features:", len(df.columns) - 1)

print("Target Column:", target_column)

print("Dataset Saved Successfully!")

print("\nStudent Performance Dataset is Ready!")