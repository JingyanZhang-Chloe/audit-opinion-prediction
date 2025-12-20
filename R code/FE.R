library(fixest)

# Read data
data <- read.csv("~/PycharmProjects/Stats and Comp/merged_data.csv")

# Variables
num_vars <- c("debt","debt_to_equity","debt_to_assets","che",
              "current_ratio","quick_ratio","ebitda","roa","roe",
              "mkvalt","firm_size","ni")

# FE logit; fixef.rm='perfect' will automatically drop FE levels causing perfect fit
est <- feglm(
  GOING_CONCERN ~ debt + debt_to_equity + debt_to_assets + che +
    current_ratio + quick_ratio + ebitda + roa + roe +
    mkvalt + firm_size + ni | industry_bucket + fyear,
  data = data,
  family = binomial("logit"),
  fixef.rm = "perfect",     # drop FE levels that perfectly predict
  glm.iter = 10000,
  glm.tol  = 1e-8
)

est_clean <- feglm(
  GOING_CONCERN ~ debt_to_assets +
    current_ratio + firm_size + ni | industry_bucket + fyear,
  data = data,
  family = binomial("logit"),
  fixef.rm = "perfect",     # drop FE levels that perfectly predict
  glm.iter = 10000,
  glm.tol  = 1e-8
)


summary(est)
summary(est_clean)
fixef(est)
fixef(est_clean)
