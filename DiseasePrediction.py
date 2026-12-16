#python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline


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
    X, 
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)


pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("lr", LogisticRegression())
])

parameters = {
    "lr__solver" : ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag'],
    "lr__max_iter" : [100,200,1000],
    "lr__intercept_scaling" : [0.1,1,10,100]
}

grid_search = GridSearchCV(
    estimator= pipeline,
    param_grid = parameters,
    cv = 5,
    n_jobs= -1
)

model_train = grid_search.fit(X_train,y_train)


#Provide the best hyperparameter
algorithm_best_parameter = model_train.best_params_


#Provide the best hyperparameter accuracy
algorithm_best_score = model_train.best_score_

algorithm_for_unseen_data = model_train.best_estimator_


#test your unseen data

unseen_data_prediction = model_train .predict(X_test)

unseen_data_accuracy_score = accuracy_score(y_test,unseen_data_prediction)

unseen_data_precision_score = precision_score(y_test,unseen_data_prediction,average= "weighted")


unseen_data_recall_score = recall_score(y_test,unseen_data_prediction,average= "weighted")

unseen_data_classification_report = classification_report(y_test,unseen_data_prediction)


#Execute Program


print(f"unseen_data_precision_score is {unseen_data_precision_score} \n ")



print(f"unseen_data_recall_score is {unseen_data_recall_score} \n " )


print(f"unseen_data_classification_report is  \n {unseen_data_classification_report}\n " )


print(f"unseen_data_accuracy_score is  {unseen_data_accuracy_score}\n ")


print(f"algorithm best parameter is  {algorithm_best_parameter}\n")


print(f"algorithm_best_score is  {algorithm_best_score}\n")

print(f"algorithm_for_unseen_data is  {algorithm_for_unseen_data}\n")
