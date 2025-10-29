# guide-gb-test
## Binaries
1. `rBayesianOptimization` - https://cran.r-project.org/web/packages/rBayesianOptimization/index.html
2. `xgboost` - https://cran.r-project.org/web/packages/xgboost/index.html
3. `gbm` - https://cran.r-project.org/web/packages/gbm/index.html
4. `catboost` - https://github.com/catboost/catboost/releases


# Initial set up for cross validation
1. If running GUIDE-GB, set `GUIDE_GB_ROOT` as folder path.

# Note:
1. on AUC
    - it would default the levels where control = 0 and case = 1
```
Setting levels: control = 0, case = 1
Setting direction: controls < cases
```
