# DATA analysis

data <- read.csv("~/PycharmProjects/Stats and Comp/merged_data.csv")

num_vars <- c("debt","debt_to_equity","debt_to_assets","che",
              "current_ratio","quick_ratio","ebitda","roa","roe",
              "mkvalt","firm_size","ni")
summary(data)

# Standarize our numerical cols
data_std = data
data_std[num_vars] = scale(data_std[num_vars])
summary(data_std)

cov(data_std[num_vars])

# GG plot 
library(ggplot2)
library(reshape2)

corr <- cor(data_std[num_vars])

melted_corr <- melt(corr)

ggplot(melted_corr, aes(x=Var1, y=Var2, fill=value)) +
  geom_tile() +
  scale_fill_gradient2(low="blue", high="red", mid="white", midpoint=0,
                       limit=c(-1,1)) +
  theme(axis.text.x = element_text(angle=45, hjust=1)) +
  ggtitle("Correlation Heatmap")

# Pair Plot
library(GGally)
install.packages("ggplot2")
install.packages("GGally")
GGally::ggpairs(data_std[num_vars])

# PCA
pca <- prcomp(data_std[num_vars], scale = FALSE)
summary(pca)
plot(pca, type="l")

# quasi-complete separation

install.packages("brglm2")
library(brglm2)
install.packages("detectseparation")
library(detectseparation)

y <- data_std$GOING_CONCERN

X <- model.matrix(
  ~ debt + debt_to_equity + debt_to_assets + che +
    current_ratio + quick_ratio + ebitda + roa + roe +
    mkvalt + firm_size + ni +
    factor(industry_bucket) + factor(fyear),
  data = data_std
)

detect_separation(X, y)

X_baseline <- model.matrix(
  ~ debt + debt_to_equity + debt_to_assets + che +
    current_ratio + quick_ratio + ebitda + roa + roe +
    mkvalt + firm_size + ni,
  data = data_std
)

detect_separation(X_baseline, y)
