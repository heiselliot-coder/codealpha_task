import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score,recall_score,roc_auc_score,f1_score )


# DATASET TO BE WORKING WITH WAS RETRIEVE FROM kAGGLE.



# LOAD DATASET
df = pd.read_csv(r"C:\Users\USER\OneDrive\Documents\credict record.csv")


df  =df[[
    "Annual_Income",
    "Credit_Mix",
    "Monthly_Inhand_Salary",
    "OutstandingDebt",
    "Amount_invested_monthly",
    "Payment_of_Min_Amount",
    "Monthly_Balance",
    "Total_EMI_per_month"
    ]]







# CLEAN YOUR CREDIT_MIX
# REMOVE ROWS  WITH "_"

df = df[
       (df["Credit_Mix"]!="") &
       (df["Credit_Mix"]!="_") &
       df["Credit_Mix"].notna()
]



#CLEAN Total_EMI_per_month
# REMOVE ROWS  WITH "", "_" AND NaN

df = df[df["Total_EMI_per_month"].notna()]
df = df[df["Total_EMI_per_month"]!=""]


# CLEAN YOUR  Monthly_Inhand_Salary
# REMOVE ROWS  WITH "" AND NaN

df = df[
        (df["Monthly_Inhand_Salary"].notna()) &
        (df["Monthly_Inhand_Salary"]!="")
]


#CLEAN ANNUAL_INCOME
# REMOVE ROWS  WITH "_" AND NaN


df = df[df["Annual_Income"]!=""]
df = df[df["Annual_Income"].notna()]



# Clean Amount_invested_monthly
# REMOVE ROWS  WITH "_" AND NaN

df["Amount_invested_monthly"] = df["Amount_invested_monthly"].str.replace("_","",regex = False)
df = df[df["Amount_invested_monthly"].notna()]
df = df[df["Amount_invested_monthly"]!=""]



# Clean OutstandingDebt

df = df[df["OutstandingDebt"]!=""]
df = df[df["OutstandingDebt"].notna()]

# Clean Monthly_balance

df = df[df["Monthly_Balance"].notna()]
df["Monthly_Balance"] = df["Monthly_Balance"].str.replace("_","",regex = False)




#print(df.to_string())


#CONVERT  MONTHLY_BALANCE TO NUMERICALS

#CONVERT  Monthly_Inhand_Salary TO NUMERICALS
df["Monthly_Inhand_Salary"] = pd.to_numeric(df["Monthly_Inhand_Salary"])

df["Amount_invested_monthly"] = pd.to_numeric(df["Amount_invested_monthly"])


df["Annual_Income"] = pd.to_numeric(df["Annual_Income"])
pd.set_option('display.float_format', '{:.0f}'.format)


df["OutstandingDebt"] = pd.to_numeric(df["OutstandingDebt"])


df["Monthly_Balance"] = pd.to_numeric(df["Monthly_Balance"])

df["Total_EMI_per_month"] = pd.to_numeric(df["Total_EMI_per_month"])





#Get Payment_of_Min_Amount_to_dummies  

Payment_of_Min_Amount_to_dummies  = pd.get_dummies(
                                                df["Payment_of_Min_Amount"],
                                                dtype = int,
                                                drop_first= True
                                                  )

#print(Credit_Mix_to_dummies)


#Concate df,Payment_of_Min_Amount_to_dummies

df = pd.concat([df,Payment_of_Min_Amount_to_dummies],axis="columns")

#print(df.to_string())



# Create Your feature values 

X = df[["Annual_Income","Monthly_Inhand_Salary","OutstandingDebt","Monthly_Balance","Total_EMI_per_month","No","Yes","Amount_invested_monthly"]]
#print(X.dtype)



y = df["Credit_Mix"]
#print(y.count())

#print(df.columns.tolist())

#print(y)

# SPLIT YOUR DATASET FOR TRAINING AND TESTING 
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size= 0.20,
      random_state=42,
      stratify=y
      )


# USE  DecisionTree ALGORITHM



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)



model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

# TRAIN YOUR MODEL

model_train = model.fit(X_train, y_train)

#$PREDICTIONS OF UNSEEN DATASET SET 

prediction_y = model.predict(X_test)


# TESTING ACCURACY METRICS 

probability = model.predict_proba(X_test)

roc_auc = roc_auc_score(
    y_test,
    probability,
    multi_class="ovr",
    average="weighted"
)



prediction_model_precision = precision_score(y_test,prediction_y,average="weighted")


prediction_model_recall = recall_score(y_test,prediction_y,average="weighted")


prediction_model_f1_score = f1_score(y_test,prediction_y,average="weighted")





#PRINT YOUR ACCURACY METRICS FOR THE MODEL 


print(f"ROC-AUC: {roc_auc}")

print(f"precision_score: {prediction_model_precision}")

print(f"prediction_model_recall: {prediction_model_recall}")

print(f"prediction_model_f1_score: {prediction_model_f1_score}")

