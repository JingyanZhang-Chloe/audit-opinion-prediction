from data import fundamental_data
from data import audit_data
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer


def replace_inf_with_nan(df, cols):
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    return df

def clean_data(dataset, column_names=None):
    if column_names is None:
        return dataset

    missing = []
    for name in column_names:
        if name not in dataset.columns:
            missing.append(name)

    if missing:
        raise Exception('Missing columns: {}'.format(missing))

    dataset = dataset[column_names].copy()
    dataset = dataset.replace([np.inf, -np.inf], np.nan)
    dataset = dataset.dropna()
    dataset = dataset.drop_duplicates()
    return dataset

def merge(fundamental_data, audit_data, columns_1, columns_2, left_keys=None, right_keys=None):

    if left_keys is None:
        left_keys = ['tic', 'fyear']
    if right_keys is None:
        right_keys = ['BEST_EDGAR_TICKER', 'FISCAL_YEAR_OF_OP']

    clean_fundamental_data = clean_data(fundamental_data, columns_1)
    clean_audit_data = clean_data(audit_data, columns_2)

    merged = pd.merge(
        clean_fundamental_data,
        clean_audit_data,
        left_on=left_keys,
        right_on=right_keys,
        how='inner'
    )

    return merged

controls = ['debt', 'debt_to_equity', 'debt_to_assets', 'che',
             'current_ratio', 'quick_ratio', 'ebitda', 'roa', 'roe', 'mkvalt', 'firm_size', 'ni', 'gvkey', 'sic']
linking_or_FE = ['tic', 'fyear', 'industry_bucket']
columns_1 = controls + linking_or_FE
columns_2 = ['BEST_EDGAR_TICKER', 'FISCAL_YEAR_OF_OP', 'GOING_CONCERN']

fundamental_data["debt"] = fundamental_data["dltt"] + fundamental_data["dlc"]
fundamental_data["debt_to_equity"] = (fundamental_data["dltt"] + fundamental_data["dlc"]) / fundamental_data["ceq"]
fundamental_data["debt_to_assets"] = (fundamental_data["dltt"] + fundamental_data["dlc"]) / fundamental_data["at"]
fundamental_data["current_ratio"] = fundamental_data["act"] / fundamental_data["lct"]
fundamental_data["quick_ratio"] = (fundamental_data["act"] - fundamental_data["invt"]) / fundamental_data["lct"]
fundamental_data["roa"] = fundamental_data["ni"] / fundamental_data["at"]
fundamental_data["roe"] = fundamental_data["ni"] / fundamental_data["ceq"]
fundamental_data["firm_size"] = np.log1p(fundamental_data["at"].clip(lower=0))
fundamental_data['industry_bucket'] = ((fundamental_data['sic'] // 100).astype('Int64')).astype('category')

merged_data = merge(fundamental_data, audit_data, columns_1, columns_2)

print(merged_data.select_dtypes(include='number')[controls + ['GOING_CONCERN']].cov())

merged_data.to_csv('merged_data.csv', index=False)


