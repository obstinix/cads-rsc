"""Command line: python -m cads [iris | cars | sales | unemployment | all]"""

import argparse

from . import cars, iris, sales, unemployment


def report_iris(r):
    low, high = r["test_accuracy_95_interval"]
    return (f"{r['chosen']}: {r['test_correct']} of {r['test']} test flowers correct "
            f"({r['test_accuracy']:.1%}, 95% interval {low:.0%} to {high:.0%})")


def report_cars(r):
    return (f"{r['chosen']}: average error {r['test_mae_lakh']:.2f} lakh on unseen vehicle models "
            f"(median price: {r['test_mae_lakh_median_price']:.2f}), R² {r['test_r2']:.3f}")


def report_sales(r):
    return f"{r['chosen']}: RMSE {r['test_rmse']:.2f} thousand units on {r['test']} test markets, R² {r['test_r2']:.3f}"


def report_unemployment(r):
    low, high = r["median_change_95_interval"]
    return (f"{r['states_with_increase']} of {r['states_compared']} states had higher unemployment in April and May 2020; "
            f"median change {r['median_change_points']:+.1f} points (95% interval {low:.1f} to {high:.1f})")


STUDIES = {
    "iris": (iris.run, report_iris),
    "cars": (cars.run, report_cars),
    "sales": (sales.run, report_sales),
    "unemployment": (unemployment.run, report_unemployment),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m cads", description="Runs the studies and writes results/.")
    parser.add_argument("study", choices=[*STUDIES, "all"], nargs="?", default="all")
    choice = parser.parse_args().study
    for name in STUDIES if choice == "all" else [choice]:
        run, report = STUDIES[name]
        print(f"{name}: {report(run())}", flush=True)


if __name__ == "__main__":
    main()
