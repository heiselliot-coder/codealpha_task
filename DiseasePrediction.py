#python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


# DATASET TO BE WORKING WITH WAS RETRIEVE FROM kAGGLE. 
# LOAD DATASET
patient_infor = pd.read_csv(r"C:\Users\USER\OneDrive\Desktop\ML assignement\Diabetes_prediction_Datasets.csv")




# SELECT FEATURES
patient_infor = patient_infor[[
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes"
]]


# REPLACE TARGET VALUES
patient_infor["diabetes"] = patient_infor["diabetes"].replace({
    1: "Diabetic",
    0: "Non - Diabetic"
})


# SELECT FIRST 300 ROWS
patient_infor = patient_infor[:4000]


# FEATURES AND TARGET
X = patient_infor[[
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]]

y = patient_infor["diabetes"]


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)


# FEATURE SCALING
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


# CREATE AND TRAIN MODEL
model = SVC(
    C=1,
    kernel="linear",
    probability=True,
    random_state=42
)
model.fit(X_train, y_train)


# PREDICTION
prediction_y = model.predict(X_test)


# NEW PATIENT PREDICTION
new_patient = pd.DataFrame(
    [[27, 0, 0, 24.78, 6.2, 159]],
    columns=[
        "age",
        "hypertension",
        "heart_disease",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level"
    ]
)

new_patient_scaled = scaler.transform(new_patient)

prediction = model.predict(new_patient_scaled)

print("New Patient Prediction:", prediction)


# MODEL EVALUATION
model_accuracy = accuracy_score(y_test, prediction_y)

model_precision = precision_score(
    y_test, prediction_y, average="weighted"
)

model_recall = recall_score(
    y_test, prediction_y, average="weighted"
)


print(f"Model Accuracy: {model_accuracy}")
print(f"Model Precision: {model_precision}")
print(f"Model Recall: {model_recall}")


# CLASSIFICATION REPORT
print(classification_report(y_test, prediction_y))