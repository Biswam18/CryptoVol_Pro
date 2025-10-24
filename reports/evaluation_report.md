
# Cryptocurrency Volatility Prediction - Model Evaluation Report

## Summary Statistics

                           mse      rmse       mae      mape        r2  mae_percentage  mean_true  std_true  mean_pred  std_pred  directional_accuracy
RandomForest      1.431557e-06  0.001196  0.000253  0.000201  0.999999        0.022817   1.108332  1.118741   1.108331  1.118761              1.000000
XGBoost           9.125859e-06  0.003021  0.001202  0.000975  0.999993        0.108462   1.108332  1.118741   1.108334  1.118634              0.999330
GradientBoosting  2.489273e-06  0.001578  0.000736  0.000792  0.999998        0.066423   1.108332  1.118741   1.108355  1.118764              0.998828
LinearRegression  1.139608e-03  0.033758  0.024220  0.037638  0.999089        2.185227   1.108332  1.118741   1.108753  1.121027              0.933032
Ridge             3.643123e-07  0.000604  0.000359  0.000419  1.000000        0.032424   1.108332  1.118741   1.108339  1.118721              0.999665
Lasso             5.618105e-02  0.237025  0.128015  0.126515  0.955112       11.550271   1.108332  1.118741   1.111035  1.057665              0.823539
SVR               1.302610e+00  1.141320  0.574383  0.344048 -0.040771       51.824075   1.108332  1.118741   0.710610  0.255332              0.647413

## Best Performing Model
**Model**: Ridge
**R² Score**: 1.0000
**RMSE**: 0.000604
**MAE**: 0.000359

## Model Rankings

### By R² Score:
Ridge               1.000000
RandomForest        0.999999
GradientBoosting    0.999998
XGBoost             0.999993
LinearRegression    0.999089
Lasso               0.955112
SVR                -0.040771

### By RMSE:
Ridge               0.000604
RandomForest        0.001196
GradientBoosting    0.001578
XGBoost             0.003021
LinearRegression    0.033758
Lasso               0.237025
SVR                 1.141320

### By MAE:
RandomForest        0.000253
Ridge               0.000359
GradientBoosting    0.000736
XGBoost             0.001202
LinearRegression    0.024220
Lasso               0.128015
SVR                 0.574383

## Key Insights

1. **Best Model**: Ridge achieved the highest R² score of 1.0000
2. **Worst Model**: SVR had the lowest R² score of -0.0408
3. **Average R² Score**: 0.8448
4. **Standard Deviation of R²**: 0.3908

## Recommendations

1. **Primary Model**: Use Ridge for production deployment
2. **Ensemble Approach**: Consider combining top 3 models for improved robustness
3. **Feature Importance**: Analyze feature importance for the best performing model
4. **Hyperparameter Tuning**: Further optimize the best model's hyperparameters
        