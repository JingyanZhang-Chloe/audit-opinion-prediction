import pandas as pd
import statsmodels.formula.api as smf
import numpy as np

merged_data = pd.read_csv('../../merged_data.csv')
df = merged_data.copy()

# Statistical analysis
total_num_per_industry = df.groupby('industry_bucket').size()
total_GOING_CONCERN_per_industry = df.groupby('industry_bucket')['GOING_CONCERN'].sum()
stats_df = pd.DataFrame({
    'Total Obs': total_num_per_industry,
    'GOING_CONCERN = 1': total_GOING_CONCERN_per_industry
})
stats_df_problem = stats_df[
    (stats_df['Total Obs'] == stats_df['GOING_CONCERN = 1']) |
    (stats_df['GOING_CONCERN = 1'] == 0)
]
print(stats_df_problem)


df["GOING_CONCERN"] = df["GOING_CONCERN"].astype(int)

num_cols = ['debt','debt_to_equity','debt_to_assets','che',
            'current_ratio','quick_ratio','ebitda','roa','roe','mkvalt','firm_size','ni']

# mimic behavior of sklearn for now, directly using statsmodel without regulation gives error
from sklearn.preprocessing import StandardScaler
df[num_cols] = StandardScaler().fit_transform(df[num_cols])

# Classical FE: add categorical fixed effects with C()
formula = (
    "GOING_CONCERN ~ "
    + " + ".join(num_cols) +
    " + C(industry_bucket) + C(fyear)"
)

# Logit with FE (Wald/robust SE recommended)
model = smf.logit(formula, data=df)
res = model.fit_regularized(method='l1', L1_wt=0.0, alpha=1.0, maxiter=2000)
print(res.summary())
