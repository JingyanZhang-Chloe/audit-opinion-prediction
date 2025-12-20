from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report, average_precision_score
from imblearn.pipeline import Pipeline
import numpy as np
import pandas as pd

# Load data from csv
merged_data = pd.read_csv('../../merged_data.csv')
# TODO
## Ask about which var to use for output variable (going concern or opinion text)

y = merged_data['GOING_CONCERN']
X = merged_data[['debt', 'debt_to_equity', 'debt_to_assets', 'che',
             'current_ratio', 'quick_ratio', 'ebitda', 'roa', 'roe', 'mkvalt', 'firm_size', 'ni']]

# Split training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# standardize training data
scaler = StandardScaler()

# pipe to avoid fitting without feature names
pipe = Pipeline(
    [
        ('scaler', scaler),
        ('sampler', SMOTE(random_state=42)),
        ('clf', LogisticRegression(max_iter=1000, verbose=0))
    ]
)

# Train
pipe.fit(X_train, y_train)

# Test on testing data
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, y_pred)
result_df = pd.DataFrame({
    "predicted_going_concern": y_pred,
    "true_going_concern": y_test
})
wrong_prediction_index = result_df["true_going_concern"] != result_df["predicted_going_concern"]
result_wrong = result_df[wrong_prediction_index]

# Printout the result from the regression
print("Num of wrong prediction", result_wrong.count())
print(acc)

zero_prediction_index = result_df["predicted_going_concern"] == 0
non_zero_prediction_index = result_df["predicted_going_concern"] != 0
num_of_0s = np.sum(zero_prediction_index)
num_of_1s = np.sum(non_zero_prediction_index)
assert num_of_0s + num_of_1s == len(result_df)

# printout num of pred for each class
print("number of 0s predicted: ", num_of_0s)
print("number of 1s predicted: ", num_of_1s)

# Problem Observing

## Check that the class is actually unbalenced
print("Distribution of GOING_CONCERN:")
print(y.value_counts())
print("Proportion of class 1 (GC=1):", y.mean())

## Using predicted probability instead of class
y_pred_proba = pipe.predict_proba(X_test)
proba_going_concern = y_pred_proba[:, 1]
proba_not_going_concern = y_pred_proba[:, 0]
balenced_acc = balanced_accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, proba_going_concern)
prauc = average_precision_score(y_test, proba_going_concern)
conf_matrix = confusion_matrix(y_test, y_pred)
print("Accuracy:", acc)
print("Balanced Accuracy:", balenced_acc)
print("ROC-AUC:", roc)
print("PR-AUC:", prauc)
print("Confusion Matrix:\n", conf_matrix)
