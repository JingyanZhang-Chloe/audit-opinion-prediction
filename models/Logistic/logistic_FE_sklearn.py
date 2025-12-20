from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report, average_precision_score
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# --- load & prep exactly like your code ---
df = pd.read_csv('../../merged_data.csv').copy()
df['GOING_CONCERN'] = df['GOING_CONCERN'].astype(int)

num_cols = ['debt','debt_to_equity','debt_to_assets','che',
            'current_ratio','quick_ratio','ebitda','roa','roe','mkvalt','firm_size','ni']
cat_cols = ['industry_bucket','fyear']

# same scaling step you used
df[num_cols] = StandardScaler().fit_transform(df[num_cols])

X = df[num_cols + cat_cols]
y = df['GOING_CONCERN']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# one-hot for FE; drop='first' matches statsmodels’ default treatment coding with intercept
# (this keeps **all industry categories in the data**; we are NOT removing any industries)
ohe = OneHotEncoder(drop='first', handle_unknown='ignore')

pre = ColumnTransformer(
    transformers=[
        ('fe', ohe, cat_cols),
    ],
    remainder='passthrough',  # pass through the already-scaled numeric columns
    sparse_threshold=1.0
)

# L1 penalty; sklearn uses C = 1/alpha
alpha = 1.0
C = 1.0 / alpha

clf = LogisticRegression(
    penalty='l1',
    solver='saga',
    max_iter=10000,
    C=C,
    tol=1e-4,
    fit_intercept=True,
    n_jobs=-1,
    class_weight='balanced'
)

pipe = Pipeline(steps=[('pre', pre), ('clf', clf)])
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