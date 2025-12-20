import pandas as pd
import numpy as np
import statsmodels.api as sm

# --- Load & deduplicate panel (firm-year) ---
df = pd.read_csv('../merged_data.csv')
df = df.sort_values(['gvkey', 'fyear']).drop_duplicates(['gvkey', 'fyear'])

# --- Build event indicator (first going-concern year only) ---
first_gc_year = (
    df.loc[df['GOING_CONCERN'] == 1]
      .groupby('gvkey')['fyear'].min()
      .rename('gc_year')
)
df = df.merge(first_gc_year, on='gvkey', how='left')
df['event_it'] = ((df['GOING_CONCERN'] == 1) & (df['fyear'] == df['gc_year'])).astype(int)
df = df[(df['gc_year'].isna()) | (df['fyear'] <= df['gc_year'])].copy()

# --- Minimal numeric control ---
x = pd.to_numeric(df.get('che', np.nan), errors='coerce')
df['log_che'] = np.log1p(x.where(x > 0))

# --- Fixed Effect ---
FE_year = pd.get_dummies(df['fyear'], drop_first=True, dtype=float).add_prefix('fyear_')
FE_ind = pd.get_dummies(df['industry_bucket'], drop_first=True, dtype=float).add_prefix('industry_')
controls = ['log_che',
            'current_ratio', 'firm_size', 'mkvalt', 'ni', 'debt_to_equity', 'debt_to_assets', 'ebitda', 'quick_ratio', 'roa', 'roe', 'debt']

# --- design matrix ---
X = pd.concat([FE_year, FE_ind, df[controls]], axis=1)
X = sm.add_constant(X, has_constant='add').astype(float)

# --- Outcome ---
y = df['event_it'].astype(int)
mask = y.notna() & ~X.isna().any(axis=1)
X = X.loc[mask]
y = y.loc[mask]

# --- Fit discrete-time hazard ridge-penalized ---
model = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.CLogLog()))
res = model.fit_regularized(alpha=0.1, L1_wt=0.0)  # alpha↑ => stronger ridge

# --- Output -- coefficients and hazard ratios ---
coef = res.params.sort_index()[controls]
hr = np.exp(coef)[controls]
out = pd.DataFrame({'beta': coef, 'HR': hr})
print(out)
