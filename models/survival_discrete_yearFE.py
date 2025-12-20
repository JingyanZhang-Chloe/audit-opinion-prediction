import pandas as pd
import statsmodels.api as sm
import numpy as np

df = pd.read_csv('../merged_data.csv')
df = df.sort_values(['gvkey','fyear']).drop_duplicates(['gvkey','fyear'])

# --- Survival setup ---
first_gc_year = (df.loc[df['GOING_CONCERN'] == 1]
                   .groupby('gvkey')['fyear'].min()
                   .rename('gc_year'))
df = df.merge(first_gc_year, on='gvkey', how='left')
df['event_it'] = ((df['GOING_CONCERN']==1) & (df['fyear']==df['gc_year'])).astype(int)
df = df[(df['gc_year'].isna()) | (df['fyear'] <= df['gc_year'])].copy()
df['at_risk'] = 1

# --- Light transforms to tame scale (minimal) ---
x = df['che'].replace([np.inf,-np.inf], np.nan)
df['log_che'] = np.log1p(x.where(x>=0, np.nan))

# --- Year FE ---
FE_year = pd.get_dummies(df['fyear'], drop_first=True, dtype=float).add_prefix('fyear_')

# --- Controls (MINIMAL FIXES) ---
#   - remove 'industry_classification' (nonsense ratio)
#   - use actual columns df[controls], not the list of names
controls = ['log_che',
            'current_ratio', 'log_at', 'mkvalt', 'firm_size', 'ni', 'debt_to_equity', 'debt_to_assets', 'ebitda', 'quick_ratio', 'roa', 'roe', 'debt']
controls = [c for c in controls if c in df.columns]  # keep only existing
# X_controls = df[controls].replace([np.inf,-np.inf], np.nan)

def num(x):
    return pd.to_numeric(x, errors='coerce').replace([np.inf,-np.inf], np.nan)

def z(s):
    s = num(s)
    q1,q99 = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(q1,q99)
    m,sd = s.mean(), s.std(ddof=0)
    return (s-m)/sd if sd and np.isfinite(sd) else s*0

X_controls = pd.DataFrame({
    'log_at_z': z(df['firm_size']),
    'roa_z': z(df['roa']),
    'current_ratio_z': z(df['current_ratio']),
    'dta_z': z(df['debt_to_assets']),
    'ni_z': z(df['ni']),          # keep one of {ni_z, ebitda_z}
    # 'ebitda_z': z(df['ebitda']), # optional alternative to ni_z
    'log_che_z': z(df['log_che'])
})

# --- Assemble design matrix ---
X = pd.concat([FE_year, X_controls], axis=1)
X = X.apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)

# Drop rows with any NaN in X or y
mask = df['event_it'].notna() & ~X.isna().any(axis=1)
y = df.loc[mask, 'event_it'].astype(int)
X = sm.add_constant(X.loc[mask], has_constant='add')
groups = df.loc[mask, 'gvkey']

# Optional: drop zero-variance columns
zero_var = X.columns[X.nunique() <= 1].tolist()
if zero_var:
    X = X.drop(columns=zero_var)

# --- Fit GLM (CLogLog) ---
model = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.CLogLog()))
try:
    res = model.fit(cov_type='cluster', cov_kwds={'groups': groups}, maxiter=100)
except Exception as e:
    # tiny ridge as fallback if separation remains
    res = model.fit_regularized(alpha=1e-3, L1_wt=0.0)

print(res.summary())

# --- Hazard ratios (only for controls that survived matrix build) ---
# Hazard ratios table
hr = np.exp(res.params)
ci = np.exp(res.conf_int())
out = pd.DataFrame({'HR': hr, 'CI_low': ci[0], 'CI_high': ci[1], 'p': res.pvalues})
print(out)