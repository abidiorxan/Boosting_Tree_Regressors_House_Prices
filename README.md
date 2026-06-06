# House Prices - Boosting Tree Regressors

XGBoost, LightGBM and CatBoost compared on the Kaggle House Prices: Advanced Regression Techniques dataset (Ames Housing, 1460 homes and 79 features each). The task is to predict SalePrice.

I built this to put the three boosting libraries side by side, and mostly to try CatBoost's native categorical handling, since the dataset has 43 categorical columns.

## Results

Test set (30% holdout), RMSE on the log scale:

| Model | Test RMSE | Test R² |
|---|---|---|
| CatBoost (native cat) | 0.1228 | 0.911 |
| CatBoost Optuna | 0.1243 | 0.910 |
| XGBoost Optuna | 0.1292 | 0.902 |
| LightGBM Optuna | 0.1298 | 0.901 |
| LightGBM default | 0.1326 | 0.896 |
| XGBoost default | 0.1383 | 0.887 |

The headline result: untuned CatBoost with native categorical features beat every Optuna-tuned model. Passing categoricals straight to CatBoost via `cat_features` works better than label-encoding them first.

Top five drivers of price by feature importance: OverallQual (19.9%), GrLivArea (15.4%), GarageCars, YearBuilt, TotalBsmtSF. Overall quality and living area dominating the price makes sense.

## Pipeline

1. EDA - target distribution and missing value check
2. Preprocessing - fill categorical NaNs with 'Missing Value', numeric NaNs with the column median, then label encode
3. log1p transform on SalePrice (skew was 1.88)
4. 70/30 train/test split
5. Compare four default models
6. Optuna tuning for LightGBM, XGBoost and CatBoost
7. Feature importance bar plot and SHAP summary
8. Refit CatBoost on features with >1% importance
9. Predicted vs Actual scatter and residual histogram
10. Generate submission.csv on the test set

## How to run

You need `train.csv` and `test.csv`. Download them from Kaggle and put them in the same folder as the notebook:

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

Then run the cells top to bottom. The first `%pip install` cell sets up the packages (xgboost, lightgbm, catboost, optuna, shap).

The CatBoost Optuna section is the slowest part. Took about 3-4 minutes on my machine.

## Libraries

Python 3, pandas, numpy, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, matplotlib.

## Why there's no VIF or standardization

Tree-based models don't need VIF or feature scaling. Splits are invariant to monotonic transformations of the features, so scale doesn't matter, and correlated features don't inflate coefficients the way they do in linear models, since there are no coefficients to begin with - each split just picks whichever feature gives the best gain. These steps are critical in linear regression but unnecessary here.

## Next steps

- Feature engineering (TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF, house age, and so on)
- Stacking or blending the top models
- Wider Optuna tuning (10-20 trials was light)
- Try LightGBM's native categorical handling to see if it matches CatBoost