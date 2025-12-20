import pandas as pd
import os

if os.path.exists('datasets_/fundamental_data.pkl'):
    print("Loading pre-saved data...")
    fundamental_data = pd.read_pickle('datasets_/fundamental_data.pkl')
else:
    print("Loading raw CSV and cleaning...")
    fundamental_data = pd.read_csv('datasets_/fundamental_data.csv', low_memory=False)
    # data clean comes here
    fundamental_data.to_pickle('datasets_/fundamental_data.pkl')

if os.path.exists('datasets_/audit_data.pkl'):
    print("Loading pre-saved data...")
    audit_data = pd.read_pickle('datasets_/audit_data.pkl')
else:
    print("Loading raw CSV and cleaning...")
    audit_data = pd.read_csv('datasets_/opinion.csv', low_memory=False)
    # data clean comes here
    audit_data.to_pickle('datasets_/audit_data.pkl')

