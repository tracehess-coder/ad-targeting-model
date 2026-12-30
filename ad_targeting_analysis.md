Which Mobile Ads Are Worth Buying?
================
Trace Hess

- [Data](#data)
- [Does seeing a mix of ads lead to more
  clicks?](#does-seeing-a-mix-of-ads-lead-to-more-clicks)
- [Which information predicts a
  click?](#which-information-predicts-a-click)
- [Which ad views are worth buying?](#which-ad-views-are-worth-buying)
- [Splitting a limited budget](#splitting-a-limited-budget)
- [Limitations](#limitations)

A game company pays for every ad it shows in mobile apps, but only earns
money when someone clicks. This analysis predicts which ad views are
likely to get a click, then works out which ones are worth paying for.

**Short answer**

- People click more when they have seen a wider mix of ads earlier in
  the session.
- A user’s past click rate is the most useful information for predicting
  the next click.
- Buying only the 5,000 most promising ad views nearly doubles the
  return on each dollar, from 3.5 to 6.8. It also earns less total
  profit than buying everything, so it makes sense only when the budget
  is limited or the money has a better use.

## Data

The data comes from a field experiment. Each row is the eighth ad shown
to a user in one app session, and it is always the company’s own ad. The
seven ads before it were chosen at random.

| Column         | Meaning                                                 |
|----------------|---------------------------------------------------------|
| `click`        | 1 if the user clicked the ad, 0 if not                  |
| `variety`      | Number of different ads seen earlier in the session     |
| `rep`          | Number of repeated ads earlier in the session           |
| `adimpsession` | Times the company’s ad appeared earlier in the session  |
| `ctruser`      | The user’s click rate before the session                |
| `imptotal`     | Ads the user saw before the session                     |
| `varietytotal` | Different ads the user saw before the session           |
| `adimptotal`   | Times the user saw the company’s ad before the session  |
| `timeofday`    | 1 = late night, 2 = morning, 3 = afternoon, 4 = evening |

The dataset came with a course and is not shared here, so the code shows
how the results were made but cannot be rerun without it.

``` r
library(ggplot2)
library(rpart)
library(xgboost)
library(pROC)

load("variety_train.RData")
load("variety_test.RData")

data.frame(data = c("train", "test"),
           ad_views = c(nrow(variety_train), nrow(variety_test)),
           click_rate = round(c(mean(variety_train$click), mean(variety_test$click)), 4))
```

       data ad_views click_rate
    1 train    63283     0.1134
    2  test    21095     0.1126

## Does seeing a mix of ads lead to more clicks?

This chart shows the click rate for each level of ad variety. The bars
show 95% confidence intervals.

``` r
ctr <- aggregate(click ~ variety, variety_train, mean)
ctr$n <- as.vector(table(variety_train$variety))
ctr$margin <- 1.96 * sqrt(ctr$click * (1 - ctr$click) / ctr$n)

ggplot(ctr, aes(factor(variety), click)) +
  geom_col(fill = "steelblue", width = 0.7) +
  geom_errorbar(aes(ymin = click - margin, ymax = click + margin), width = 0.2) +
  scale_y_continuous(labels = function(x) paste0(100 * x, "%")) +
  labs(x = "Different ads seen earlier in the session", y = "Click rate") +
  theme_minimal()
```

![](ad_targeting_analysis_files/figure-gfm/variety-chart-1.png)<!-- -->

The click rate climbs from 2.8% after one ad on repeat to 17.5% after
six different ads. The small dip at seven is within the margin of error.

The earlier ads were random, so this should be an effect of variety and
not a sign that certain users see more variety. If the randomization
worked, variety should be unrelated to anything about the user before
the session.

``` r
before.session <- c("ctruser", "imptotal", "varietytotal", "adimptotal")
round(cor(variety_train$variety, variety_train[, before.session]), 3)
```

         ctruser imptotal varietytotal adimptotal
    [1,]  -0.005    0.003        0.001      0.002

All four correlations are close to zero, which supports reading this as
cause and effect. More variety also means fewer repeats, so the effect
could come from seeing new ads, avoiding repeated ones, or both.

## Which information predicts a click?

Three sets of information are compared: what happened in this session,
what the user did before it, and everything together. Each set is tested
with a decision tree (CART) and XGBoost. A plain logistic regression
using everything is included as a simple benchmark.

``` r
in.session <- c("variety", "rep", "adimpsession")
everything <- c("timeofday", before.session, in.session)

fit_cart <- function(train, new, columns, depth) {
  model <- rpart(reformulate(columns, "click"), data = train,
                 control = rpart.control(cp = 0.00032))
  as.numeric(predict(model, new))
}

fit_xgb <- function(train, new, columns, depth) {
  settings <- list(objective = "reg:squarederror", eta = 0.1, max_depth = depth,
                   min_child_weight = 5, gamma = 5, nthread = 2)
  model <- xgb.train(params = settings, nrounds = 100,
                     data = xgb.DMatrix(data.matrix(train[, columns]), label = train$click))
  predict(model, xgb.DMatrix(data.matrix(new[, columns])))
}

fit_logistic <- function(train, new, columns, depth) {
  model <- glm(reformulate(columns, "click"), family = binomial, data = train)
  as.numeric(predict(model, new, type = "response"))
}

models <- list(
  "CART, this session"       = list(fit_cart, in.session, NA),
  "XGBoost, this session"    = list(fit_xgb, in.session, 6),
  "CART, before session"     = list(fit_cart, before.session, NA),
  "XGBoost, before session"  = list(fit_xgb, before.session, 6),
  "CART, everything"         = list(fit_cart, everything, NA),
  "XGBoost, everything"      = list(fit_xgb, everything, 4),
  "Logistic, everything"     = list(fit_logistic, everything, NA)
)

run_model <- function(m, train, new) m[[1]](train, new, m[[2]], m[[3]])
get_auc <- function(actual, predicted) as.numeric(auc(roc(actual, predicted, quiet = TRUE)))
```

Models are scored with AUC: the chance that a random click is ranked
above a random non-click. A score of 0.5 is guessing and 1 is perfect.
The model is chosen with 5-fold cross-validation on the training data,
not on the test data. The test column shows how each model did on data
it had never seen.

``` r
set.seed(472)
fold <- sample(rep(1:5, length.out = nrow(variety_train)))

cv.auc <- sapply(models, function(m) {
  mean(sapply(1:5, function(k) {
    train <- variety_train[fold != k, ]
    held.out <- variety_train[fold == k, ]
    get_auc(held.out$click, run_model(m, train, held.out))
  }))
})

test.predictions <- lapply(models, run_model, train = variety_train, new = variety_test)
test.auc <- sapply(test.predictions, function(p) get_auc(variety_test$click, p))

knitr::kable(data.frame(cv_auc = round(cv.auc, 3), test_auc = round(test.auc, 3)))
```

|                         | cv_auc | test_auc |
|:------------------------|-------:|---------:|
| CART, this session      |  0.580 |    0.576 |
| XGBoost, this session   |  0.587 |    0.581 |
| CART, before session    |  0.624 |    0.638 |
| XGBoost, before session |  0.627 |    0.642 |
| CART, everything        |  0.643 |    0.657 |
| XGBoost, everything     |  0.653 |    0.663 |
| Logistic, everything    |  0.658 |    0.664 |

- **History before the session beats activity in the session.**
- **Using everything is best,** because the two kinds of information add
  to each other.
- **The simple model holds its own.** Logistic regression scored highest
  in cross-validation and tied XGBoost on the test data. It is also
  easier to explain, so it is used from here on.

Most of the predictive power comes from two columns:

``` r
past.clicks <- glm(click ~ ctruser, binomial, variety_train)
plus.variety <- glm(click ~ ctruser + variety, binomial, variety_train)

round(c(past_click_rate = get_auc(variety_test$click, predict(past.clicks, variety_test)),
        plus_variety = get_auc(variety_test$click, predict(plus.variety, variety_test))), 3)
```

    past_click_rate    plus_variety 
              0.643           0.661 

The user’s past click rate alone scores as well as all four
before-session columns together. Adding ad variety gets within 0.003 of
the full model.

No model is highly accurate. An AUC of 0.66 is far from perfect, but it
is enough to sort ad views into better and worse groups, as the next
check shows.

``` r
test <- variety_test
test$predicted <- test.predictions[["Logistic, everything"]]
test <- test[order(-test$predicted), ]
test$group <- rep(1:10, each = ceiling(nrow(test) / 10))[1:nrow(test)]

groups <- aggregate(cbind(predicted, actual = click) ~ group, test, mean)

ggplot(groups, aes(factor(group))) +
  geom_col(aes(y = actual), fill = "steelblue", width = 0.7) +
  geom_point(aes(y = predicted), size = 2.5) +
  scale_y_continuous(labels = function(x) paste0(100 * x, "%")) +
  labs(x = "Test ad views, from most to least promising (10 equal groups)",
       y = "Click rate", subtitle = "Bars are actual clicks, dots are predictions") +
  theme_minimal()
```

![](ad_targeting_analysis_files/figure-gfm/calibration-1.png)<!-- -->

The model sorts ad views well. The top group was clicked 23.6% of the
time and the bottom group 2.3%. Predictions are close to the actual
click rates for most groups, but too high for the least promising one.

## Which ad views are worth buying?

Each ad view costs \$0.05 and each click is worth \$2. ROI is profit
divided by cost, so an ROI of 3.5 means \$3.50 of profit for every \$1
spent.

``` r
cost <- 0.05
click.value <- 2

results <- data.frame(bought = seq_len(nrow(test)))
results$profit <- cumsum(test$click) * click.value - results$bought * cost
results$roi <- results$profit / (results$bought * cost)

results[c(5000, nrow(test)), ]
```

          bought  profit      roi
    5000    5000 1700.00 6.800000
    21095  21095 3697.25 3.505333

``` r
# Resample the test data 2,000 times to see how much the ROI gain could move by chance.
set.seed(472)
gain <- replicate(2000, {
  s <- test[sample(nrow(test), replace = TRUE), c("click", "predicted")]
  s <- s[order(-s$predicted), ]
  roi <- function(clicks) mean(clicks) * click.value / cost - 1
  roi(s$click[1:5000]) - roi(s$click)
})
round(quantile(gain, c(0.025, 0.975)), 2)
```

     2.5% 97.5% 
     2.93  3.65 

Buying every ad view returns \$3.51 for each \$1 spent. Buying only the
top 5,000 returns \$6.80. The resampling puts the gain between 2.9 and
3.7, so it is well beyond chance.

``` r
ggplot(results[results$bought >= 500, ], aes(bought, profit)) +
  geom_line(color = "steelblue", linewidth = 1) +
  geom_vline(xintercept = 5000, linetype = "dashed", color = "grey40") +
  annotate("text", x = 5200, y = 400, label = "top 5,000", hjust = 0, color = "grey30") +
  scale_x_continuous(labels = scales::comma) +
  scale_y_continuous(labels = scales::dollar) +
  labs(x = "Ad views bought, most promising first", y = "Total profit") +
  theme_minimal()
```

![](ad_targeting_analysis_files/figure-gfm/profit-chart-1.png)<!-- -->

**A higher ROI is not the same as more profit.** Buying everything earns
\$3,697 in total, while the top 5,000 earn \$1,700. An ad view breaks
even at a click rate of 2.5%. Only the least promising group falls below
that, at 2.3%, so most of the weaker ads still add a little profit.

The top 5,000 bring in 46% of the profit for 24% of the cost. That is
the better plan when the budget is limited or the money saved can earn
more somewhere else.

## Splitting a limited budget

Suppose there is \$1,000 to spend, and the other option is price
promotions with an ROI of 5. Every \$1 in promotions brings back \$6, so
an ad view is the better buy only if its \$0.05 brings back at least
\$0.30. With clicks worth \$2, that takes a predicted click rate of 15%.

``` r
budget <- 1000
promo.roi <- 5

plan <- data.frame(ads_bought = seq(0, 20000, by = 500))
plan$ad_spend <- plan$ads_bought * cost
plan$ad_revenue <- c(0, cumsum(test$predicted)[plan$ads_bought]) * click.value
plan$promo_spend <- budget - plan$ad_spend
plan$total_revenue <- plan$ad_revenue + plan$promo_spend * (1 + promo.roi)

best <- plan[which.max(plan$total_revenue), ]
best
```

       ads_bought ad_spend ad_revenue promo_spend total_revenue
    10       4500      225   1839.112         775      6489.112

``` r
sum(test$predicted >= 0.15)
```

    [1] 4532

The best split is to buy the top 4,500 ad views for \$225 and put the
other \$775 into promotions. The model predicts \$6,489 in total
revenue, compared with \$6,000 from promotions alone. Using the actual
clicks in the test data, the same plan brings in \$6,466.

The 15% rule gives nearly the same answer: 4,532 ad views have a
predicted click rate of at least 15%.

## Limitations

- The users in the experiment were more active than average, so results
  may not carry over to everyone.
- The \$2 click value is an assumption. A lower value would make fewer
  ad views worth buying.
- Every ad view costs the same here. In practice, better ones often cost
  more.
- The variety effect was measured on one company’s ad in the eighth spot
  of a session.
- XGBoost was run with fixed settings. Tuning it might improve its
  score.
