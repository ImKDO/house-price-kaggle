"""Обучение моделей и прогноз цен: python solve.py --data ./data"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

MODELS = ("elastic_net", "ridge", "svr", "catboost", "lightgbm", "xgboost")
SEED = 77
ABSENT = [
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MasVnrType",
]
ABSENT_ZERO = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
]
QUALITIES = [
    "ExterQual",
    "ExterCond",
    "KitchenQual",
    "HeatingQC",
    "BsmtQual",
    "FireplaceQu",
    "GarageQual",
]
GRADE = {"Absent": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
LOG_FEATURES = [
    "LotFrontage",
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "MiscVal",
    "HouseAge",
    "RemodelAge",
    "GarageAge",
    "PorchArea",
    "FinishedBasement",
    "TotalInteriorArea",
]


def features(houses):
    x = houses.drop(columns=["Id", "SalePrice"]).copy()
    x[ABSENT_ZERO] = x[ABSENT_ZERO].fillna(0)
    x[ABSENT] = x[ABSENT].fillna("Absent")
    x["MSSubClass"] = x["MSSubClass"].astype(str)
    text_columns = x.select_dtypes(exclude="number").columns
    x[text_columns] = x[text_columns].fillna("Unknown").astype(str)

    x["HouseAge"] = (x.YrSold - x.YearBuilt).clip(lower=0)
    x["RemodelAge"] = (x.YrSold - x.YearRemodAdd).clip(lower=0)
    garage_built = x.GarageYrBlt.where(
        x.GarageYrBlt.between(1850, x.YrSold + 1), x.YearBuilt
    )
    x["GarageAge"] = (x.YrSold - garage_built).clip(lower=0).where(x.GarageCars > 0, 0)
    x["EffectiveAge"] = 0.55 * x.HouseAge + 0.45 * x.RemodelAge
    x["WasRemodeled"] = (x.YearRemodAdd > x.YearBuilt).astype(int)
    x["SoldAsNew"] = (x.SaleType == "New").astype(int)
    x["SaleSeason"] = np.sin((x.MoSold - 1) * np.pi / 6)
    x["FinishedBasement"] = x.BsmtFinSF1 + x.BsmtFinSF2
    x["BasementFinishRatio"] = x.FinishedBasement / x.TotalBsmtSF.clip(lower=1)
    x["PorchArea"] = x[
        ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
    ].sum(axis=1)
    x["TotalInteriorArea"] = x.GrLivArea + x.TotalBsmtSF
    x["AreaPerRoom"] = x.GrLivArea / x.TotRmsAbvGrd.clip(lower=1)
    x["TotalBathrooms"] = (
        x.FullBath + 0.5 * x.HalfBath + 0.7 * x.BsmtFullBath + 0.35 * x.BsmtHalfBath
    )
    x["FootprintShare"] = x["1stFlrSF"] / x.LotArea.clip(lower=1)
    x["FrontageResidual"] = x.LotFrontage - 0.65 * np.sqrt(x.LotArea)
    x["LogEffectiveArea"] = np.log(
        x.GrLivArea
        + 0.62 * x.FinishedBasement
        + 0.22 * x.BsmtUnfSF
        + 0.25 * x.GarageArea
        + 0.10 * x.PorchArea
        + 0.016 * x.LotArea
    )
    for col in QUALITIES:
        x[col + "Grade"] = x[col].map(GRADE).astype(float)
    x["FunctionalGrade"] = x.Functional.map(
        {
            "Sal": 0,
            "Sev": 1,
            "Maj2": 2,
            "Maj1": 3,
            "Mod": 4,
            "Min2": 5,
            "Min1": 6,
            "Typ": 7,
        },
    ).astype(float)
    x["QualityCurve"] = (x.OverallQual - 5) ** 2
    x["ConditionCurve"] = (x.OverallCond - 5) ** 2
    x["ConditionByAge"] = x.OverallCond * np.log1p(x.HouseAge)
    x["AreaByQuality"] = x.LogEffectiveArea * (x.OverallQual - 5)
    x["ZoneByNeighborhood"] = x.Neighborhood + "/" + x.MSZoning
    x["StyleByNeighborhood"] = x.Neighborhood + "/" + x.BldgType

    linear = x.copy()
    linear[LOG_FEATURES] = np.log1p(linear[LOG_FEATURES].clip(lower=0))
    return x, linear


def encode_linear(train, predict):
    numbers = train.select_dtypes("number").columns
    categories = train.select_dtypes(exclude="number").columns
    pipeline = ColumnTransformer(
        [
            (
                "numbers",
                make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                ),
                numbers,
            ),
            (
                "categories",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=3,
                    sparse_output=False,
                ),
                categories,
            ),
        ]
    )
    return pipeline.fit_transform(train), pipeline.transform(predict)


def fit_models(tree, linear, y, fit_idx, predict_idx, threads):
    # Убираем две аномальные сделки только из обучения.
    implausible = (tree.GrLivArea.iloc[fit_idx].to_numpy() > 4000) & (
        y[fit_idx] < np.log(300000)
    )
    fit_idx = fit_idx[~implausible]
    train, evaluate = tree.iloc[fit_idx], tree.iloc[predict_idx]
    train_linear, eval_linear = encode_linear(
        linear.iloc[fit_idx], linear.iloc[predict_idx]
    )
    labels = y[fit_idx]
    cats = train.select_dtypes(exclude="number").columns.tolist()
    train_lgb, eval_lgb = train.copy(), evaluate.copy()
    for col in cats:
        dtype = pd.CategoricalDtype(train[col].unique())
        train_lgb[col] = train[col].astype(dtype)
        values = evaluate[col].where(evaluate[col].isin(dtype.categories))
        eval_lgb[col] = values.astype(dtype)
    catboost = CatBoostRegressor(
        iterations=1750,
        depth=5,
        learning_rate=0.024,
        l2_leaf_reg=4,
        random_seed=SEED,
        thread_count=threads,
        logging_level="Silent",
        allow_writing_files=False,
        cat_features=cats,
        one_hot_max_size=12,
    )
    lgb = LGBMRegressor(
        n_estimators=1400,
        num_leaves=7,
        learning_rate=0.025,
        min_child_samples=14,
        feature_fraction=0.78,
        subsample=0.83,
        subsample_freq=1,
        reg_lambda=1.6,
        n_jobs=threads,
        verbosity=-1,
        force_col_wise=True,
        random_state=SEED,
    )
    xgb = XGBRegressor(
        n_estimators=1350,
        max_depth=3,
        learning_rate=0.024,
        min_child_weight=3,
        subsample=0.76,
        colsample_bytree=0.64,
        reg_lambda=5.5,
        n_jobs=threads,
        tree_method="hist",
        random_state=SEED,
    )
    # Бустинги предсказывают поправку к оценке по площади.
    anchor_train = 0.55 * train.LogEffectiveArea.to_numpy()
    anchor_eval = 0.55 * evaluate.LogEffectiveArea.to_numpy()
    forecasts = []
    with threadpool_limits(limits=threads):
        for model in (
            ElasticNet(alpha=0.00056, l1_ratio=0.86, max_iter=25000, tol=1e-6),
            Ridge(alpha=11),
            SVR(C=12, epsilon=0.013, gamma=0.00049),
        ):
            model.fit(train_linear, labels)
            forecasts.append(model.predict(eval_linear))

        catboost.fit(train, labels - anchor_train)
        forecasts.append(catboost.predict(evaluate) + anchor_eval)

        lgb.fit(train_lgb, labels - anchor_train)
        forecasts.append(lgb.predict(eval_lgb) + anchor_eval)

        xgb.fit(train_linear, labels - anchor_train)
        forecasts.append(xgb.predict(eval_linear) + anchor_eval)
    return np.column_stack(forecasts)


def rmse(labels, forecasts):
    return float(np.sqrt(np.mean((labels - forecasts) ** 2)))


def model_scores(labels, forecasts):
    return {name: rmse(labels, forecasts[:, i]) for i, name in enumerate(MODELS)}


def fit_blend(labels, forecasts):
    n = forecasts.shape[1]
    start = np.full(n, 1 / n)
    reg = 0.00022

    def loss(weights):
        return np.mean((forecasts @ weights - labels) ** 2) + reg * np.sum(
            (weights - start) ** 2
        )

    result = minimize(
        loss,
        start,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12},
    )
    return result.x / result.x.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    start = perf_counter()
    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    y = np.log(train["SalePrice"].to_numpy())
    target_bins = pd.qcut(y, 10, labels=False)
    dev, holdout = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        stratify=target_bins,
        random_state=SEED,
    )
    test_idx = np.arange(len(train), len(train) + len(test))
    tree, linear = features(pd.concat([train, test], ignore_index=True))
    oof = np.empty((len(dev), len(MODELS)))
    holdout_bag, test_bag = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    for fold, (train_pos, val_pos) in enumerate(
        cv.split(dev, target_bins[dev]), start=1
    ):
        indices = np.concatenate([dev[val_pos], holdout, test_idx])
        preds = fit_models(
            tree,
            linear,
            y,
            dev[train_pos],
            indices,
            args.threads,
        )
        n_valid = len(val_pos)
        holdout_end = n_valid + len(holdout)
        oof[val_pos] = preds[:n_valid]
        holdout_bag.append(preds[n_valid:holdout_end])
        test_bag.append(preds[holdout_end:])
        errors = model_scores(y[dev[val_pos]], preds[:n_valid])
        print(
            f"Fold {fold}: "
            + ", ".join(f"{name}={val:.5f}" for name, val in errors.items()),
            flush=True,
        )

    weights = fit_blend(y[dev], oof)
    report = {
        "metric": "RMSE on log(SalePrice)",
        "development_rows": len(dev),
        "holdout_rows": len(holdout),
        "inner_cv_rmsle": model_scores(y[dev], oof),
        "inner_cv_ensemble_rmsle": rmse(y[dev], oof @ weights),
        "blend_weights": dict(zip(MODELS, weights)),
    }
    holdout_forecasts = fit_models(tree, linear, y, dev, holdout, args.threads)
    holdout_forecasts = 0.8 * holdout_forecasts + 0.2 * np.mean(holdout_bag, axis=0)
    report["holdout_rmsle_by_model"] = model_scores(y[holdout], holdout_forecasts)
    holdout_predictions = holdout_forecasts @ weights
    report["holdout_rmsle"] = rmse(y[holdout], holdout_predictions)
    print(
        f"Independent holdout log RMSE ({len(holdout)} rows): {report['holdout_rmsle']:.5f}",
        flush=True,
    )

    final = fit_models(
        tree,
        linear,
        y,
        np.arange(len(train)),
        test_idx,
        args.threads,
    )
    prices = np.exp((0.8 * final + 0.2 * np.mean(test_bag, axis=0)) @ weights)
    output = pd.DataFrame({"Id": test["Id"], "SalePrice": prices})
    output.to_csv(args.output, index=False, float_format="%.6f")
    report["elapsed_seconds"] = round(perf_counter() - start, 1)
    report["test_rows"] = len(output)
    args.output.with_name("validation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote {len(output)} prices to {args.output}", flush=True)


if __name__ == "__main__":
    main()
