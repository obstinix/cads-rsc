# cads

Four small data-science studies in Python: iris species, used-vehicle prices, sales and advertising, and unemployment in India during the 2020 lockdown. They share one approach to evaluation, and every number below comes from the saved files in [`results/`](results).

![Terminal session running all four studies and the tests](assets/demo.gif)

| Study | Question | Result |
|---|---|---|
| [Unemployment](#unemployment-in-india) | What changed with the lockdown? | Up in 26 of 27 states, by a median of 11.5 percentage points |
| [Vehicle prices](#used-vehicle-prices) | What does a used vehicle sell for? | Average error 1.32 lakh rupees on vehicle models never seen before; guessing the median gives 3.50 |
| [Sales](#sales-and-advertising) | How do sales relate to ad budgets? | A linear model with interactions predicts best, R² 0.987 on 40 test markets |
| [Iris](#iris-species) | Which species is it? | 29 of 30 test flowers correct, 95% interval 83% to 99% |

## Run it

Needs Python 3.11 or later.

```bash
git clone https://github.com/obstinix/cads-rsc.git
cd cads-rsc
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m cads              # or: python -m cads iris | cars | sales | unemployment
python -m pytest
```

Each study writes a `metrics.json` and a figure to `results/<study>/`. The unemployment study downloads its data on first use.

## How models are chosen

```mermaid
flowchart LR
    D[Data] --> S{Split once}
    S -->|80%| T[Training part]
    S -->|20%| H[Test part]
    T --> CV[Cross-validate every model<br/>on the same folds]
    CV --> B[Best mean score]
    B --> F[Refit on the training part]
    F --> E[Score once]
    H --> E
    E --> M[metrics.json and figure]
```

The test part plays no role in choosing a model. Scaling and encoding happen inside each fold, and every comparison includes a trivial baseline.

| File | Role |
|---|---|
| [`cads/common.py`](cads/common.py) | Model comparison, saving results, chart style |
| [`cads/iris.py`](cads/iris.py), [`cars.py`](cads/cars.py), [`sales.py`](cads/sales.py), [`unemployment.py`](cads/unemployment.py) | One study each |
| [`tests/test_cads.py`](tests/test_cads.py) | Data integrity, splits, statistics, reproducibility |

## Unemployment in India

![Monthly rates for urban and rural areas, and the change per state](results/unemployment/unemployment.png)

The pooled rate was 7.8% in February 2020, 24.2% in April and 11.0% in June. Comparing May 2019 to February 2020 with April and May 2020, the rate rose in 26 of 27 states. The median change was +11.5 points (95% bootstrap interval 5.1 to 16.1).

- Rates are pooled by head count, so a large state counts for more than a small one.
- Jammu & Kashmir, the only state with a decrease, has no April figure. Its lockdown value is May alone.
- The figures come from a survey, and small states move a lot from month to month.
- Fourteen months are too few to separate seasonal effects. The study describes a change; it does not isolate the effect of the lockdown.

## Used-vehicle prices

![Model comparison, predictions, and feature importance](results/cars/cars.png)

The data has 299 cars and two-wheelers of 97 models. The way it is split changes the answer. Average error in lakh rupees (1 lakh = 100,000), by cross-validation:

| Model | Random rows | Unseen vehicle models |
|---|---|---|
| Gradient boosting | **0.62** | 1.00 |
| Random forest | 0.66 | 1.07 |
| Ridge regression on log prices | 0.81 | **0.79** |
| Median price | 3.26 | 3.27 |

With random rows, the same vehicle model lands on both sides of the split, and tree models profit from having seen it. On vehicle models they have not seen, ridge regression does best. The study uses the second setting. The price when new matters most, followed by age.

The test error (1.32) is higher than in cross-validation (0.79) because the split put more expensive cars in the test part: 40% cost over 10 lakh when new, against 16% of the training part. They cause 73% of the total error. The median error is 19% of the price.

## Sales and advertising

![Model comparison, predictions, and sales against TV budget by radio budget](results/sales/sales.png)

Budgets are in thousand dollars and sales in thousand units, for 200 markets.

| Channel | Extra sales per extra $1,000, plain linear model | 95% interval |
|---|---|---|
| Radio | 189 units | 167 to 209 |
| TV | 46 units | 42 to 49 |
| Newspaper | −1 unit | −13 to 12 |

Newspaper budgets correlate with sales (0.23), but once TV and radio are accounted for there is no measurable relation left. Adding interactions cuts the cross-validated error from 1.66 to 0.66, because sales rise faster with TV budget where the radio budget is high.

These are associations in observed data. They do not show what would happen if a budget were changed.

## Iris species

![Petal measurements, model comparison, and confusion matrix](results/iris/iris.png)

Five models reach 94.5% to 96.5% in repeated cross-validation, which is well within one standard deviation of each other. The support vector machine has the highest mean and gets 29 of 30 test flowers right. With 30 flowers, one mistake is worth 3.3 points, so the interval matters more than the headline.

## Data

| File | Source | Notes |
|---|---|---|
| `data/iris.csv` | Fisher (1936), [Kaggle copy](https://www.kaggle.com/datasets/saurabh00007/iriscsv) | Checked against the scikit-learn copy |
| `data/advertising.csv` | [An Introduction to Statistical Learning](https://www.statlearning.com/resources-first-edition) | Checked against the book's file |
| `data/cars.csv` | [Kaggle](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars), CC0 | Two exact duplicates are dropped when loading |
| Unemployment | [Kaggle](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india) | Downloaded and checked by SHA-256, not redistributed here |

## Limitations

- The datasets are small and well known. The value is in the evaluation, not in the models.
- Vehicle prices are from 2018 or earlier and cover few expensive cars.
- Prices and rates are as published by the sources. They were not verified independently.
