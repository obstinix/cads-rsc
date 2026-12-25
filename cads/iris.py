"""Which iris species is a flower, given four measurements?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .common import AQUA, BLUE, DATA, ORANGE, SEED, SURFACE, compare_models, plot_comparison, save_figure, save_json

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def load():
    data = pd.read_csv(DATA / "iris.csv")
    return data[FEATURES], data["Species"].str.removeprefix("Iris-")


def models():
    return {
        "Most frequent class": DummyClassifier(),
        "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=SEED),
        "Nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Support vector machine": make_pipeline(StandardScaler(), SVC()),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }


def run():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    table = compare_models(models(), X_train, y_train, folds, {"accuracy": "accuracy"})
    chosen = table["accuracy"].idxmax()

    model = models()[chosen].fit(X_train, y_train)
    predicted = model.predict(X_test)
    correct = int((predicted == y_test).sum())
    interval = binomtest(correct, len(y_test)).proportion_ci(method="wilson")
    species = sorted(y.unique())
    matrix = confusion_matrix(y_test, predicted, labels=species)

    results = {
        "rows": len(X), "train": len(X_train), "test": len(X_test),
        "cross_validation": table.to_dict("index"),
        "chosen": chosen,
        "test_accuracy": accuracy_score(y_test, predicted),
        "test_correct": correct,
        "test_accuracy_95_interval": [interval.low, interval.high],
        "test_macro_f1": f1_score(y_test, predicted, average="macro"),
        "species": species,
        "confusion_matrix": matrix.tolist(),
    }
    save_json("iris", results)
    draw(X, y, table, chosen, matrix, species)
    return results


def draw(X, y, table, chosen, matrix, species):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.9), width_ratios=[1.1, 1, 0.9], layout="constrained")
    for name, color, marker in zip(species, (BLUE, ORANGE, AQUA), "os^"):
        rows = y == name
        axes[0].scatter(X.loc[rows, "PetalLengthCm"], X.loc[rows, "PetalWidthCm"], s=36, color=color, marker=marker, edgecolor=SURFACE, linewidth=0.8, label=name)
    axes[0].set(title="Petal size separates the species", xlabel="Petal length (cm)", ylabel="Petal width (cm)")
    axes[0].legend(frameon=False)

    plot_comparison(axes[1], table.drop(index="Most frequent class"), "accuracy", "Cross-validated accuracy (mean ± SD)", chosen)
    axes[1].set_title("Model comparison, training part")

    axes[2].imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
    for (row, column), count in np.ndenumerate(matrix):
        axes[2].text(column, row, count, ha="center", va="center", fontsize=12, color="white" if count > matrix.max() / 2 else "black")
    axes[2].set_xticks(range(3), species)
    axes[2].set_yticks(range(3), species)
    axes[2].grid(False)
    axes[2].set(title=f"Chosen model, {matrix.sum()} test flowers", xlabel="Predicted", ylabel="Actual")
    save_figure("iris", "iris", figure)
