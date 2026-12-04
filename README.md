# Prediction_of_house_prices_Sales_County

House price prediction on the King County sales dataset. The goal is to predict the sale price of a house from its size, quality, age and location. Four models are built in separate Jupyter notebooks: OLS regression, spline regression (Ridge), support vector regression (SVR) and Random Forest.

Main result: on the test set, the three models evaluated in dollars are close (R² 0.862 to 0.870) and none is best on every metric. The spline model has the lowest RMSE (140,054 USD) and the Random Forest has the lowest MAE (72,284 USD). The Random Forest also uses latitude and longitude, which the other models do not. OLS is evaluated on the log price (test R² 0.875) and is not directly comparable.

## Dataset

- Source: Kaggle, [harlfoxem/housesalesprediction](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), file `kc_house_data.csv`.
- Size: 21,613 rows and 21 columns in the raw file; 16 columns after preparation.
- Sale dates in the raw file: 2014-05-02 to 2015-05-27.
- Target: `price`, the sale price in USD.

| Feature | Description |
|---|---|
| `sqft_living`, `sqft_lot` | Living area and lot area in square feet |
| `bedrooms`, `bathrooms`, `floors` | Number of bedrooms, bathrooms and floors |
| `grade`, `condition`, `view` | Ordinal ratings |
| `waterfront` | Waterfront property (0/1) |
| `yr_built` | Construction year |
| `renovated`, `basement` | Derived 0/1 flags |
| `zipcode`, `lat`, `long` | Location (70 zip codes) |

## Repository structure

| Path | Content |
|---|---|
| [data_prep.ipynb](data_prep.ipynb) | Downloads the data and creates `data/house_prices.csv` |
| [models/OLS_regression_model.ipynb](models/OLS_regression_model.ipynb) | OLS regression on log price, with diagnostics |
| [models/splines_based_model.ipynb](models/splines_based_model.ipynb) | Spline features with Ridge regression |
| [models/SVM_model.ipynb](models/SVM_model.ipynb) | SVR with an RBF kernel |
| [models/RF_regressor_model.ipynb](models/RF_regressor_model.ipynb) | Random Forest regression |
| [data/kc_house_data.csv](data/kc_house_data.csv) | Raw data |
| [data/house_prices.csv](data/house_prices.csv) | Prepared data used by the model notebooks |
| [figures/](figures/) | Plots saved by the notebooks |
| [requirements.txt](requirements.txt) | Python dependencies (minimum versions) |
| [.devcontainer/devcontainer.json](.devcontainer/devcontainer.json) | Dev Container definition (Python 3.15) |

Comments and plot labels in the notebooks are mostly in Polish.

## Methodology

### Data cleaning and preparation

Done in `data_prep.ipynb`:

- `date` is parsed into `year` and `month`.
- `renovated` is set to 1 where `yr_renovated` is not 0.
- `basement` is set to 1 where `sqft_basement` is not 0; `sqft_basement` is then dropped.
- `id`, `year`, `month`, `sqft_above`, `sqft_living15`, `sqft_lot15` and `yr_renovated` are dropped.

The notebook contains no outlier removal and no separate missing-value handling step.

### Features by model

All model notebooks compute `age = 2015 - yr_built`.

| Model | Target during fitting | Features and transformations |
|---|---|---|
| OLS | `log(price)` | `log(sqft_living)`, `bathrooms`, `floors`, `waterfront`, `view`, `condition`, `grade`, `age`, `renovated`, `basement`, categorical `zipcode` |
| Splines + Ridge | `log1p(price)` | Cubic splines with quantile knots on `sqft_living` and `bathrooms`; `log1p` and scaling on `grade`; scaling on `age`, `floors`, `view`, `condition`; 0/1 flags and `zipcode` dummies unchanged |
| SVR (RBF) | `log1p(price)` | Scaled `bathrooms`, `sqft_living`, `floors`, `view`, `condition`, `grade`, `age`; 0/1 flags and `zipcode` dummies unchanged |
| Random Forest | `price` | `bathrooms`, `sqft_living`, `floors`, `waterfront`, `view`, `condition`, `grade`, `age`, `renovated`, `basement`, `lat`, `long`, ordinal-encoded `zipcode` |

### Train/test split

All four notebooks use `train_test_split` with `test_size=0.2` and `random_state=42` on the same rows in the same order: 17,290 training and 4,323 test observations.

### Cross-validation and tuning

- **OLS:** no cross-validation or tuning. Fitted with HC3 robust standard errors. The Breusch-Pagan test indicates heteroskedasticity (p about 4e-189). The highest variance inflation factor among the checked numeric features is 4.23 (`log_sqft_living`).
- **Splines + Ridge:** grid search with 5-fold CV over the number of knots (4 to 8) and Ridge `alpha` (0.01 to 1000). Selected values: TODO (not printed in the saved output).
- **SVR:** grid search with 5-fold CV over `C`, `epsilon` and `gamma` (27 combinations) on a random subsample of 4,000 training rows. The selected values (`C=10`, `epsilon=0.2`, `gamma=0.01`) were then used to refit on the full training set. The final model has 3,717 support vectors (21.5% of training rows).
- **Random Forest:** randomized search, 30 candidates, 5-fold CV on the training set. Selected: `n_estimators=300`, `max_features=0.5`, `min_samples_leaf=1`, `min_samples_split=2`, `max_depth=None`. CV RMSE: 127,878 USD (standard deviation across folds 10,311 USD).

## Results

Test set metrics in USD, taken from the saved notebook outputs:

| Model | RMSE | MAE | MAPE | R² | Train R² |
|---|---|---|---|---|---|
| Splines + Ridge (tuned) | 140,054 | 77,684 | 14.0% | 0.870 | 0.878 |
| SVR (tuned) | 141,065 | 74,944 | 13.5% | 0.868 | 0.901 |
| Random Forest (tuned) | 144,211 | 72,284 | 13.1% | 0.862 | TODO |

Before tuning, the spline model had test RMSE 140,041, MAE 77,851 and R² 0.870, so tuning changed little. SVR with its initial hyperparameters had test RMSE 159,017, MAE 81,008 and R² 0.833.

OLS is reported on the natural log of price, so it is listed separately:

| Model | Test RMSE (log price) | Test MAE | Test R² (log price) | Train R² (log price) |
|---|---|---|---|---|
| OLS | 0.1888 | TODO | 0.875 | 0.873 |

Notes on comparability:

- The OLS R² and RMSE are on a different scale from the first table and must not be ranked against it.
- The Random Forest uses a different feature set (it adds `lat` and `long`).
- The results come from a single test split, without confidence intervals. The differences between the three models in the first table are small.

## Key findings

- **No single best model.** The ranking depends on the metric: splines lead on RMSE and R², the Random Forest on MAE and MAPE.
- **The Random Forest fits the training data much more closely than unseen data.** In the learning curve at the full CV training size, training RMSE is 47,971 USD and validation RMSE is 127,878 USD ([learning curve](figures/rf_learning_curve.png)).
- **Size, grade and location matter most in the Random Forest.** Impurity-based importance ranks `sqft_living`, `grade` and `lat` highest. The permutation importance plot and printed "top 5" in the saved notebook have a reversed sign (`-perm_result.importances_mean` with a negative-RMSE scorer), so they should not be read as shown ([feature importance](figures/rf_feature_importance.png)).
- **SVR errors grow in dollar terms for expensive houses.** The residual spread widens as the predicted price rises.

![SVR predictions and residuals](figures/svm_pred_vs_actual_residuals.png)

- **Errors vary by location.** The map of Random Forest test errors shows relative error (middle) and signed residuals (right). The residual is actual minus predicted, so positive (red) values mean the model predicted too low; the Polish legend in the plot title states the opposite.

![Random Forest errors on a map](figures/rf_geo_errors.png)

The spline model's partial dependence rises steadily with `sqft_living`. For `bathrooms` it falls at the low end before rising; there are few observations in that range, so this part of the curve should be interpreted with caution.

![Partial dependence of the spline model](figures/splines_partial_dependence.png)

## How to run

Notebook order:

1. `data_prep.ipynb` (optional if you use the committed `data/house_prices.csv`). It downloads the dataset again from Kaggle, so it needs internet access, and it overwrites the files in `data/`.
2. The notebooks in `models/`, in any order. They are independent of each other. A suggested reading order is OLS, splines, SVR, Random Forest.

Run each notebook from its own folder (the default in Jupyter and VS Code), because the paths are relative. Running a notebook overwrites its plots in `figures/`.

### Dev Container

Requires Docker, VS Code and the Dev Containers extension.

1. Open the repository folder in VS Code.
2. Run **Dev Containers: Reopen in Container** from the command palette.
3. Wait for `pip install -r requirements.txt` to finish.
4. Open a notebook and select the container's Python interpreter as the kernel.

### Local virtual environment (Windows)

In PowerShell, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m jupyter lab
```

In VS Code, select `.venv\Scripts\python.exe` as the notebook kernel instead of starting Jupyter Lab.

## Limitations and next steps

Limitations:

- A single random train/test split is used for the final comparison.
- Feature sets and target scales differ between models.
- The raw data has 176 house IDs that appear more than once. `id` is dropped before splitting, so sales of the same house can end up in both the training and test sets.
- Sale date is dropped, so price changes over the period are not modelled.
- SVR hyperparameters were chosen on a 4,000-row subsample.
- `requirements.txt` sets only minimum versions, so results may differ between environments.

Possible next steps:

- Fix the sign of the permutation importance and the residual direction label in the Random Forest notebook.
- Report OLS metrics in USD, accounting for the bias introduced by back-transforming from the log scale.
- Compare all models with the same feature set, including `lat` and `long`, using repeated or nested cross-validation.
- Split by house ID so that repeat sales stay on one side of the split.
- Try gradient boosting models.
