data <- read.csv("~/PycharmProjects/Stats and Comp/merged_data.csv")

num_vars <- c("debt","debt_to_equity","debt_to_assets","che",
              "current_ratio","quick_ratio","ebitda","roa","roe",
              "mkvalt","firm_size","ni")

data_std = data
data_std[num_vars] = scale(data_std[num_vars])

library()

fit = glm(GOING_CONCERN ~ debt + debt_to_equity + debt_to_assets + che +
            current_ratio + quick_ratio + ebitda + roa + roe +
            mkvalt + firm_size + ni,
          data = data_std,
          family = binomial(link = "logit"))

summary(fit)
