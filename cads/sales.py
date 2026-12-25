"""How do sales relate to advertising budgets? Budgets are in thousand dollars, sales in thousand units."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from .common import AQUA, BLUE, DATA, ORANGE, SEED, SURFACE, compare_models, plot_comparison, plot_predictions, save_figure, save_json

CHANNELS = ["TV", "Radio", "Newspaper"]


def load():
    data = pd.read_csv(DATA / "advertising.csv")
    return data[CHANNELS], data["Sales"]


def models():
    return {
        "Mean sales": DummyRegressor(),
        "Linear": LinearRegression(),
        "Linear with interactions": make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
        "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
    }


def slopes(X, y, repeats=2000):
    """Change in sales per extra thousand dollars, with 95% bootstrap intervals."""
    rng = np.random.default_rng(SEED)
    design = np.column_stack([np.ones(len(X)), X])
    target = y.to_numpy()

    def fit(rows):
        return np.linalg.lstsq(design[rows], target[rows], rcond=None)[0][1:]

    samples = np.array([fit(rng.integers(0, len(X), len(X))) for _ in range(repeats)])
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({"slope": fit(np.arange(len(X))), "low": low, "high": high}, index=CHANNELS)


def run():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    folds = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    table = compare_models(models(), X_train, y_train, folds, {"rmse": "neg_root_mean_squared_error", "r2": "r2"})
    chosen = table["rmse"].idxmin()
    predicted = models()[chosen].fit(X_train, y_train).predict(X_test)
    effect = slopes(X, y)

    results = {
        "rows": len(X), "train": len(X_train), "test": len(X_test),
        "cross_validation": table.to_dict("index"),
        "chosen": chosen,
        "test_rmse": root_mean_squared_error(y_test, predicted),
        "test_mae": mean_absolute_error(y_test, predicted),
        "test_r2": r2_score(y_test, predicted),
        "linear_slopes": effect.to_dict("index"),
        "correlation_with_sales": X.corrwith(y).to_dict(),
    }
    save_json("sales", results)
    draw(X, y, table, chosen, y_test, predicted, effect)
    return results


def draw(X, y, table, chosen, actual, predicted, effect):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    plot_comparison(axes[0], table.drop(index="Mean sales"), "rmse", "Cross-validated RMSE (mean ± SD)", chosen)
    axes[0].set_title("Lower is better")
    plot_predictions(axes[1], actual, predicted, "sales (thousand units)")
    axes[1].set_title(f"Chosen model, {len(actual)} test markets")

    # The effect of TV spending is steeper where radio spending is high, which a purely linear model misses.
    bands = pd.cut(X["Radio"], [-1, 15, 35, 50], labels=["Radio up to 15", "Radio 15 to 35", "Radio over 35"])
    for (band, rows), color, marker in zip(X.groupby(bands, observed=True), (AQUA, ORANGE, BLUE), "^so"):
        axes[2].scatter(rows["TV"], y[rows.index], s=30, color=color, marker=marker, edgecolor=SURFACE, linewidth=0.8, label=band)
    axes[2].legend(frameon=False, title="Budget (thousand $)", alignment="left")
    axes[2].set(title="Sales rise faster with TV where radio is high", xlabel="TV budget (thousand $)", ylabel="Sales (thousand units)", ylim=(0, 33))
    save_figure("sales", "sales", figure)
