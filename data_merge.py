from data import fundamental_data
from data import audit_data
import pandas as pd


def clean_data(dataset, column_names=None):
    if column_names is None:
        return dataset

    missing = []
    for name in column_names:
        if name not in dataset.columns:
            missing.append(name)

    if missing:
        raise Exception('Missing columns: {}'.format(missing))

    dataset = dataset[column_names]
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

columns_1 = ['tic', 'fyear', 'at', 'lt', 'act', 'lct', 'oibdp', 'xint', 'che', 'ni', 'sale', 'sic', 'fic']
columns_2 = ['BEST_EDGAR_TICKER', 'FISCAL_YEAR_OF_OP', 'GOING_CONCERN']
merged_data = merge(fundamental_data, audit_data, columns_1, columns_2)

merged_data.to_csv('merged_data.csv', index=False)


