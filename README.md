# Ad Targeting Model

Predicts which mobile ad views will get a click, then works out which ones are worth paying for.

**[Read the full analysis](ad_targeting_analysis.md)**

## Key results

- **Targeting nearly doubles the return.** Buying only the 5,000 most promising ad views raises ROI from 3.5 to 6.8 on test data.
- **Higher ROI is not the same as more profit.** Buying every ad view still earns more in total ($3,697 vs $1,700). Targeting pays off when the budget is limited or the money can earn more elsewhere.
- **With $1,000 to split,** the best plan buys the top 4,500 ad views for $225 and puts $775 into price promotions.
- **Seeing a mix of ads leads to more clicks.** In a randomized experiment, the click rate rose from 2.8% after one repeated ad to 17.5% after six different ads.
- **The simplest model was enough.** Logistic regression matched XGBoost (test AUC of 0.66 for both), so the final results use it.

![Total profit by number of ad views bought](ad_targeting_analysis_files/figure-gfm/profit-chart-1.png)

## Method

1. Check whether ad variety affects clicks, using the randomized experiment
2. Compare decision trees, XGBoost, and logistic regression with 5-fold cross-validation
3. Score the models on 21,095 test ad views
4. Turn the predictions into ROI, profit, and a budget plan

## Files

- `ad_targeting_analysis.md`: the report with code, charts, and results
- `ad_targeting_analysis.Rmd`: the R Markdown source

The dataset came with a course and is not shared publicly, so the results are saved in the report. To rerun it, place `variety_train.RData` and `variety_test.RData` in this folder and knit the `.Rmd` file.

## About

Built by Trace Hess from an individual assignment in MKT 472, Marketing Management Analytics, at Simon Business School, University of Rochester. The case and data were provided by the course, taught by Ali Goli.

**Tools:** R, rpart, XGBoost, pROC, ggplot2, R Markdown
