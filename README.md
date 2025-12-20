# Project Outline

## Data

### Control variables
data: Fundamental Annual

Variable chosen: 
```
['tic', 'fyear', 'debt', 'debt_to_equity', 'debt_to_assets', 
'che', 'current_ratio', 'quick_ratio', 'ebitda', 'roa', 'roe',
'at', 'mkvalt', 'industry_classification', 'firm_size', 'ni']
```

### Output variable
data: Reversed Audit Opinion

Variable chosen: GOING_CONCERN

## Models

### Baseline Model -- Logistic model
### Improvement on Baseline

- Fixed Effects (Year & Firm): FE absorbed logistic

- Class Imbalance (Balanced Weighting)

### Survival Model

### Other Classification Model