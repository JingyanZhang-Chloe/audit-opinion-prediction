from scipy import np_maxversion
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd

# Load data from csv
merged_data = pd.read_csv('../merged_data.csv')
# TODO
## Ask about which var to use for output variable (going concern or opinion text)

y = merged_data['GOING_CONCERN']
X = merged_data[['at', 'lt', 'act', 'lct', 'oibdp', 'xint', 'che', 'ni', 'sale']]

# Split training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# standardize training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# pipe to avoid fitting without feature names
pipe = Pipeline(
    [
        ('scaler', scaler),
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
print(result_wrong)
print(result_df)
print(acc)

zero_prediction_index = result_df["predicted_going_concern"] == 0
non_zero_prediction_index = result_df["predicted_going_concern"] != 0
num_of_0s = np.sum(zero_prediction_index)
num_of_1s = np.sum(non_zero_prediction_index)
assert num_of_0s + num_of_1s == len(result_df)
print("number of 0s predicted: ", num_of_0s)
print("number of 1s predicted: ", num_of_1s)
