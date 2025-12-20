library(dplyr)
library(survival)
library(broom)

# --- 1. Load data ---
df <- read.csv("~/PycharmProjects/Stats and Comp/merged_data.csv")

# --- 2. Identify first GC year per firm ---
first_gc_year <- df %>%
  filter(GOING_CONCERN == 1) %>%
  group_by(gvkey) %>%
  summarise(gc_year = min(fyear, na.rm = TRUE))

df <- df %>%
  left_join(first_gc_year, by = "gvkey") %>%
  mutate(
    event_it = as.integer(GOING_CONCERN == 1 & fyear == gc_year),
    at_risk = as.integer(is.na(gc_year) | fyear <= gc_year)
  ) %>%
  filter(at_risk == 1)

# --- 3. Define numeric covariates ---
num_vars <- c("debt","debt_to_equity","debt_to_assets","che",
              "current_ratio","quick_ratio","ebitda","roa","roe",
              "mkvalt","firm_size","ni")

# --- 4. Clean and scale numeric vars ---
winsor <- function(x, p=0.01) {
  q <- quantile(x, probs=c(p,1-p), na.rm=TRUE)
  pmax(pmin(x, q[2]), q[1])
}

df[num_vars] <- lapply(df[num_vars], winsor, p=0.01)
df[num_vars] <- lapply(df[num_vars], scale)
df <- df %>% tidyr::drop_na(all_of(num_vars))

# --- 5. Ensure proper data types ---
df <- df %>%
  mutate(
    gvkey = as.factor(gvkey),
    fyear = as.numeric(fyear),
    industry_bucket = as.factor(industry_bucket)
  )

# --- 6. Build a "start-stop" survival frame (one row per firm-year) ---
# We'll use time = fyear, event = event_it
# (since we only have annual observations)
cox_data <- df %>%
  group_by(gvkey) %>%
  arrange(fyear, .by_group = TRUE) %>%
  mutate(
    start = fyear,
    stop = lead(fyear, default = max(fyear) + 1)
  ) %>%
  ungroup()

# --- 7. Fit Cox PH (FE-like stratification by ..., cluster by firm) ---
fml <- as.formula(
  paste0("Surv(start, stop, event_it) ~ ",
         paste(num_vars, collapse = " + "),
         " + strata(fyear) + strata(industry_bucket) + cluster(gvkey)")
)

cox_fit <- coxph(fml, data = cox_data, ties = "efron")
summary(cox_fit)

# --- 8. PH test ---
ph_test <- cox.zph(cox_fit)
print(ph_test)

# --- 9. Tidy HR table ---
tidy_hr <- broom::tidy(cox_fit, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(!grepl("^strata\\(", term)) %>%
  transmute(
    term,
    Hazard_Ratio = estimate,
    CI_low = conf.low,
    CI_high = conf.high,
    p.value
  )

print(tidy_hr)

# Optional LaTeX-ready table
knitr::kable(
  tidy_hr, digits = 4,
  caption = "Cox PH: Time to First Going Concern (clustered SE by gvkey; stratified by industry)"
)
