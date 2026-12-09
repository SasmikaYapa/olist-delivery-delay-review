"""Choose a ranking policy on past windows before evaluating later purchases."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import average_precision_score

from model_features import CATEGORIES, FEATURES

TARGET = "delivered_late"
REVIEW_SIZES = (50, 100, 217, 500)
RISK_FEATURES = FEATURES
DURATION_FEATURES = [
    col for col in FEATURES if col not in {"promised_delivery_days", "promise_weekday"}
]
DISPLAY_NAMES = {
    "catboost": "CatBoost late-risk ranking",
    "risk_plus_window": "CatBoost risk + promised window",
    "duration_gap": "CatBoost delivery-time gap",
    "risk_plus_duration": "CatBoost risk + delivery-time gap",
}


def fit_models(train):
    params = dict(
        iterations=350, depth=6, learning_rate=0.055, l2_leaf_reg=6,
        verbose=False, random_seed=42, thread_count=4,
        allow_writing_files=False, cat_features=CATEGORIES, has_time=True,
    )
    classifier = CatBoostClassifier(**params)
    classifier.fit(train[RISK_FEATURES], train[TARGET])
    duration = np.log1p((train["actual_delivery_date"] - train["purchase_day"]).dt.days)
    regressor = CatBoostRegressor(**params, loss_function="Quantile:alpha=0.85")
    regressor.fit(train[DURATION_FEATURES], duration)
    return classifier, regressor


def candidate_scores(models, orders):
    classifier, regressor = models
    raw_risk = classifier.predict(orders[RISK_FEATURES], prediction_type="RawFormulaVal")
    promised = np.log1p(orders["promised_delivery_days"].to_numpy())
    duration_gap = regressor.predict(orders[DURATION_FEATURES]) - promised
    return {
        "catboost": raw_risk,
        "risk_plus_window": raw_risk - 0.7 * promised,
        "duration_gap": duration_gap,
        "risk_plus_duration": raw_risk + 1.5 * duration_gap,
    }


def known_training(frame, cutoff):
    return frame.loc[
        (frame["purchase_day"] < cutoff) & (frame["actual_delivery_date"] < cutoff)
    ]


def rank(frame, score):
    return frame.sort_values(
        [score, "purchase_timestamp", "order_id"], ascending=[False, True, True]
    )


def choose_policy(frame, holdout_start):
    earlier, middle, later = [holdout_start - pd.Timedelta(days=n) for n in (98, 63, 28)]
    report = []
    for start, end in [(earlier, middle), (middle, later)]:
        train = known_training(frame, start)
        valid = frame.loc[
            (frame["purchase_day"] >= start) & (frame["purchase_day"] < end)
            & (frame["actual_delivery_date"] < holdout_start)
        ]
        if train[TARGET].nunique() < 2 or valid[TARGET].nunique() < 2:
            raise ValueError("Each temporal window needs both late and on-time examples.")
        models = fit_models(train)
        scores = candidate_scores(models, valid)
        scores["baseline"] = -valid["promised_delivery_days"]
        fold_scores = {
            key: float(average_precision_score(valid[TARGET], predictions))
            for key, predictions in scores.items()
        }
        report.append({
            "start": start.date().isoformat(),
            "end_exclusive": end.date().isoformat(),
            "orders": len(valid),
            "average_precision": fold_scores,
        })
    means = {
        key: float(np.mean([fold["average_precision"][key] for fold in report]))
        for key in [*DISPLAY_NAMES, "baseline"]
    }
    selected = max(DISPLAY_NAMES, key=means.get)
    return selected, report, means


def queue_results(view):
    model = rank(view, "model_priority_score")
    rule = rank(view, "baseline_priority_score")
    return [
        {
            "orders_reviewed": min(size, len(view)),
            "model_late": int(model.head(size)[TARGET].sum()),
            "rule_late": int(rule.head(size)[TARGET].sum()),
        }
        for size in REVIEW_SIZES if size <= len(view)
    ]


def backtest(frame):
    cutoff = frame["purchase_day"].iloc[int(len(frame) * 0.8)]
    selected, validation, means = choose_policy(frame, cutoff)
    print(f"Selected on validation: {DISPLAY_NAMES[selected]}", flush=True)
    train = known_training(frame, cutoff)
    holdout = frame.loc[frame["purchase_day"] >= cutoff].copy()
    if train[TARGET].nunique() != 2 or holdout[TARGET].nunique() != 2:
        raise ValueError("Training and holdout must each contain late and on-time orders.")

    predictions = candidate_scores(fit_models(train), holdout)
    holdout["model_priority_score"] = predictions[selected]
    holdout["baseline_priority_score"] = -holdout["promised_delivery_days"]
    holdout = rank(holdout, "model_priority_score")
    queues = queue_results(holdout)
    bahia = holdout.loc[holdout["customer_state"] == "BA"]
    return holdout, {
        "model_name": DISPLAY_NAMES[selected],
        "first_holdout_purchase_date": cutoff.date().isoformat(),
        "last_holdout_purchase_date": holdout["purchase_day"].max().date().isoformat(),
        "training_orders": len(train),
        "pre_cutoff_orders_with_outcome_excluded": len(frame) - len(holdout) - len(train),
        "holdout_orders": len(holdout),
        "holdout_late_orders": int(holdout[TARGET].sum()),
        "holdout_late_rate": float(holdout[TARGET].mean()),
        "model_average_precision": float(average_precision_score(
            holdout[TARGET], holdout["model_priority_score"]
        )),
        "baseline_average_precision": float(average_precision_score(
            holdout[TARGET], holdout["baseline_priority_score"]
        )),
        "validation_folds": validation,
        "validation_mean_average_precision": means,
        "holdout_review_queues": queues,
        "bahia_review_queues": queue_results(bahia),
    }
