"""What does a used vehicle sell for? Prices are in lakh rupees (1 lakh = 100,000)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .common import BLUE, DATA, SEED, compare_models, plot_comparison, plot_predictions, save_figure, save_json

NUMBERS = ["Present_Price", "Age", "Driven_kms"]
CATEGORIES = ["Fuel_Type", "Selling_type", "Transmission"]
SCORING = {"mae": "neg_mean_absolute_error", "r2": "r2"}


def load():
    data = pd.read_csv(DATA / "cars.csv").drop_duplicates().reset_index(drop=True)
    data["Age"] = data["Year"].max() - data["Year"]
    names = data["Car_Name"].str.lower().str.split().str.join(" ")
    return data[NUMBERS + CATEGORIES + ["Owner"]], data["Selling_Price"], names


def on_log_price(model):
    """Prices span 0.1 to 35, so models learn the logarithm and errors count in proportion."""
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def models():
    def encoded(numbers):
        return make_column_transformer(
            (numbers, NUMBERS),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
            remainder="passthrough",
        )

    logged = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    return {
        "Median price": DummyRegressor(strategy="median"),
        "Ridge regression": on_log_price(make_pipeline(encoded(logged), Ridge(alpha=1.0))),
        "Random forest": on_log_price(make_pipeline(encoded("passthrough"), RandomForestRegressor(n_estimators=200, random_state=SEED))),
        "Gradient boosting": on_log_price(make_pipeline(encoded("passthrough"), GradientBoostingRegressor(random_state=SEED))),
    }


def run():
    X, y, names = load()
    # The same vehicle model appears many times. Keeping each one on a single side of every split
    # measures how well the estimate works for a vehicle model that was never seen.
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, names))
    X_train, y_train, groups = X.iloc[train], y.iloc[train], names.iloc[train]
    X_test, y_test = X.iloc[test], y.iloc[test]

    table = compare_models(models(), X_train, y_train, GroupKFold(5), SCORING, groups)
    mixed = compare_models(models(), X_train, y_train, KFold(5, shuffle=True, random_state=SEED), SCORING)
    chosen = table["mae"].idxmin()

    model = models()[chosen].fit(X_train, y_train)
    predicted = model.predict(X_test)
    baseline = models()["Median price"].fit(X_train, y_train).predict(X_test)
    importance = permutation_importance(model, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=50, random_state=SEED)
    drop = pd.Series(importance.importances_mean, X.columns).sort_values(ascending=False)

    results = {
        "rows": len(X), "vehicle_models": names.nunique(), "train": len(train), "test": len(test),
        "cross_validation_unseen_vehicle_models": table.to_dict("index"),
        "cross_validation_random_rows": mixed.to_dict("index"),
        "chosen": chosen,
        "test_mae_lakh": mean_absolute_error(y_test, predicted),
        "test_median_percent_error": np.median(np.abs(predicted - y_test) / y_test) * 100,
        "test_r2": r2_score(y_test, predicted),
        "test_mae_lakh_median_price": mean_absolute_error(y_test, baseline),
        "error_increase_when_shuffled_lakh": drop.to_dict(),
    }
    save_json("cars", results)
    draw(table, chosen, y_test, predicted, drop)
    return results


def draw(table, chosen, actual, predicted, drop):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    plot_comparison(axes[0], table, "mae", "Cross-validated error in lakh (mean ± SD)", chosen)
    axes[0].set_title("Lower is better")
    plot_predictions(axes[1], actual, predicted, "price (lakh)")
    axes[1].set_title("Chosen model, unseen vehicle models")
    drop = drop[::-1]
    labels = {"Present_Price": "Price when new", "Driven_kms": "Distance driven", "Fuel_Type": "Fuel", "Selling_type": "Seller type", "Owner": "Previous owners"}
    axes[2].barh([labels.get(name, name) for name in drop.index], drop, color=BLUE, height=0.55)
    axes[2].grid(axis="y", visible=False)
    axes[2].set(title="What the estimate depends on", xlabel="Extra error when shuffled (lakh)")
    save_figure("cars", "cars", figure)
