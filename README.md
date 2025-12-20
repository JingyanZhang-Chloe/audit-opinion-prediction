# Going-Concern Risk Modeling

## Overview

This repository contains the empirical code for modeling going-concern audit opinions using a firm–year panel of U.S. public companies from 2014 to 2024. Financial statement data from Compustat are merged with audit opinion data from Audit Analytics via CIK identifiers. The objective is to study how firm-level financial fundamentals affect both the probability and the timing of going-concern warnings.

The analysis is formulated as a rare-event prediction problem under high-dimensional and highly correlated financial ratios, with explicit treatment of multicollinearity, class imbalance, and quasi-complete separation.

---

## Data

- Sample: U.S. publicly traded firms, 2014–2024  
- Sources:
  - Compustat Fundamentals Annual (accounting and financial ratios)
  - Audit Analytics (audit opinions and going-concern indicators)
- Unit of observation: firm–year  
- Outcome variable:
  - Going-concern indicator equal to 1 if a firm receives a going-concern audit opinion  
- Class imbalance:
  - Going-concern observations represent approximately 15 percent of the sample  

---

## Variables

- Leverage:
  - Total debt
  - Debt-to-assets
  - Debt-to-equity
- Liquidity:
  - Cash holdings
  - Current ratio
  - Quick ratio
- Profitability:
  - Net income
  - ROA
  - ROE
  - EBITDA
- Controls:
  - Firm size (log of total assets)
  - Market value
  - Industry classification
  - Fiscal year indicators  

---

## Methods

- Binary classification:
  - Baseline logistic regression  
  - Class-weighted logistic regression  
  - Resampling-based estimators for imbalance correction  
- Regularization:
  - L1 (lasso) and L2 (ridge) penalized logistic regression to address multicollinearity and separation  
- Fixed effects:
  - Industry and year fixed effects to control for unobserved heterogeneity  
  - Penalized and reduced specifications to ensure convergence under separation  
- Time-to-event analysis:
  - Discrete-time hazard models  
  - Cox proportional hazards models with industry and year stratification  

---

## Evaluation

- Performance metrics:
  - Balanced accuracy  
  - ROC–AUC  
  - Precision–recall AUC  
- Emphasis on minority-class detection rather than raw accuracy  

---

## Key Results

- Debt-to-assets, current ratio, net income, and firm size are the most robust predictors of going-concern risk.  
- Higher leverage increases both the likelihood and hazard of receiving a going-concern opinion.  
- Strong liquidity and profitability reduce risk and significantly delay the timing of auditor warnings.  

---

## Notes

This repository is intended for academic replication and methodological analysis, with a focus on statistical rigor, interpretability, and robust inference in rare-event financial prediction problems.
```
