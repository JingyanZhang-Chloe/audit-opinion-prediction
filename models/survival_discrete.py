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

# --- Industry FE: drop non-estimable buckets (0% or 100% event rate) ---
by_ind = df.groupby('industry_bucket').agg(at_risk=('at_risk','sum'),
                                           events=('event_it','sum'))
bad_inds = by_ind.index[(by_ind['events']==0) | (by_ind['events']==by_ind['at_risk'])].tolist()

FE_ind = pd.get_dummies(df['industry_bucket'], drop_first=True, dtype=float).add_prefix('industry_bucket_')
bad_cols = [f"industry_bucket_{b}" for b in bad_inds if f"industry_bucket_{b}" in FE_ind.columns]
FE_ind = FE_ind.drop(columns=bad_cols, errors='ignore')

# --- Controls ---
controls = ['log_che',
            'current_ratio', 'firm_size', 'mkvalt', 'ni', 'debt_to_equity', 'debt_to_assets', 'ebitda', 'quick_ratio', 'roa', 'roe', 'debt']
X_controls = df[controls].replace([np.inf,-np.inf], np.nan)

# Coerce to numeric and z-score (prevents overflow; minimal stabilization)
for c in X_controls.columns:
    X_controls[c] = pd.to_numeric(X_controls[c], errors='coerce')
    mu = X_controls[c].mean()
    sd = X_controls[c].std(ddof=0)
    if sd and np.isfinite(sd):
        X_controls[c] = (X_controls[c] - mu) / sd

# --- Assemble design matrix ---
# X = pd.concat([FE_year, FE_ind, X_controls], axis=1)
X = pd.concat([X_controls], axis=1)
X = X.apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)

# Drop rows with any NaN in X or y
mask = df['event_it'].notna() & ~X.isna().any(axis=1)
y = df.loc[mask, 'event_it'].astype(int)
X = sm.add_constant(X.loc[mask], has_constant='add')
groups = df.loc[mask, 'gvkey']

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

# --- robust selection (no KeyError if 'const' is missing) ---
want = ['const'] + controls
have = out.index.intersection(want)          # keep only those present
print(out.loc[have].sort_index())

# --- Full coefficient table ---
coef_table = pd.DataFrame({
    'beta': res.params,
    'std_err': getattr(res, 'bse', np.nan),
    'z_value': getattr(res, 'tvalues', np.nan),
    'p_value': getattr(res, 'pvalues', np.nan)
}).sort_values('beta', ascending=False)
# print(coef_table)
