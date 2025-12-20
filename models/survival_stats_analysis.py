import pandas as pd
import numpy as np

df = pd.read_csv('../merged_data.csv')
df = df.sort_values(['gvkey','fyear']).drop_duplicates(['gvkey','fyear'])

# --- Survival setup (first GC only, trim post-event) ---
first_gc_year = (df.loc[df['GOING_CONCERN'] == 1]
                   .groupby('gvkey')['fyear'].min()
                   .rename('gc_year'))
df = df.merge(first_gc_year, on='gvkey', how='left')
df['event_it'] = ((df['GOING_CONCERN'] == 1) & (df['fyear'] == df['gc_year'])).astype(int)
df = df[(df['gc_year'].isna()) | (df['fyear'] <= df['gc_year'])].copy()
df['at_risk'] = 1  # one firm–year exposure per row

# --- Core counts ---
n_firms = df['gvkey'].nunique()
n_obs = len(df)
span = (int(df['fyear'].min()), int(df['fyear'].max()))
n_events = df.groupby('gvkey')['event_it'].max().sum()
n_censored = n_firms - n_events

# --- Incidence (per firm–year) ---
exposure = df['at_risk'].sum()
ir_per_fy = df['event_it'].sum() / exposure
ir_per_1000_fy = 1000 * ir_per_fy

# --- Firm-level risk (ever GC) ---
ever_gc = df.groupby('gvkey')['event_it'].max()
pct_firms_ever_gc = 100 * ever_gc.mean()

# --- Year-by-year rates with denominators (consistent with year-FE model) ---
yr = df.groupby('fyear').agg(
    at_risk=('at_risk','sum'),
    events=('event_it','sum')
).reset_index()
yr['rate_pct'] = 100 * yr['events'] / yr['at_risk']

# --- Durations (time at risk) ---
dur = df.groupby('gvkey')['at_risk'].sum().rename('duration')
evt = df.groupby('gvkey')['event_it'].max().rename('event')
firm_level = pd.concat([dur, evt], axis=1).reset_index()
dur_summary = firm_level.groupby('event', as_index=True)['duration'].describe()

# --- Print ---
summary = {
    'n_firms': int(n_firms),
    'n_firm_years_in_risk_set': int(n_obs),
    'span_fyear': span,
    'firms_with_event': int(n_events),
    'censored_firms': int(n_censored),
    'incidence_events_per_firm_year': float(ir_per_fy),
    'incidence_per_1000_firm_years': float(ir_per_1000_fy),
    'pct_firms_ever_received_GC': float(pct_firms_ever_gc),
}
print('--- Summary ---')
for k, v in summary.items():
    print(f'{k}: {v}')

print('\n--- GC by year (counts + percent per firm-year) ---')
print(yr.sort_values('fyear').assign(rate_pct=lambda d: d['rate_pct'].round(3)))

print('\n--- Durations (years at risk) by event (0=censored, 1=event) ---')
print(dur_summary)


