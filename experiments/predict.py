"""Train response-blind duration corrections once per family."""
import numpy as np

from experiments.cache import save
from experiments.prepare import make_context
from experiments.run import feature_matrices
from surgery.learning import accuracy_display

FAMILIES = ("AT_XGB", "AT_EXTRA")


def validation_context(ctx):
    """Reserve the last fifth of training weeks. Refit all target-derived features."""
    weeks = sorted({c.monday for _, c, _ in ctx["train"]})
    cutoff = weeks[int(.8 * len(weeks))]

    def subset(late):
        items = [item for item in ctx["train"] if (item[1].monday >= cutoff) == late]
        rows = np.sort(np.concatenate([r for _, _, r in items]))
        frame = ctx["training_frame"].iloc[rows].reset_index(drop=True)
        return frame, [(k, c, np.searchsorted(rows, r)) for k, c, r in items]

    early, train = subset(False)
    late, valid = subset(True)
    return make_context(early, late, train, valid)


def candidates(family):
    if family == "AT_XGB":
        return [dict(max_depth=d, n_estimators=n, objective=loss,
                     learning_rate=.05, min_child_weight=10, subsample=.85,
                     colsample_bytree=.85, tree_method="hist")
                for d in (3, 6) for n in (150, 400)
                for loss in ("reg:absoluteerror", "reg:squarederror")]
    return [dict(n_estimators=300, min_samples_leaf=leaf, max_features=f)
            for leaf in (2, 8, 24) for f in (.6, 1.)]


def predict(family, params, cores, data, X, held):
    if family == "AT_XGB":
        from xgboost import XGBRegressor as Model
    else:
        from sklearn.ensemble import ExtraTreesRegressor as Model
    model = Model(**params, random_state=42, n_jobs=cores)
    model.fit(X, data["actual"] - data["booked"])
    return model.predict(held).astype(float)


def train(ctx, X, held, args, missing):
    valid = validation_context(ctx)
    early, late = feature_matrices(valid)
    b = valid["held"]["booked"]
    for family in missing:
        trials = []
        for params in candidates(family):
            raw = predict(family, params, args.cores, valid["fit"], early, late)
            error = valid["held"]["actual"] - b - accuracy_display(b, raw)
            trials.append(dict(params=params, mae=float(np.abs(error).mean())))
        best = min(trials, key=lambda row: row["mae"])
        print(family, best, flush=True)
        raw = predict(family, best["params"], args.cores, ctx["fit"], X, held)
        save(args.out/"policies"/family/"policy.json",
             dict(trials=trials, selected=best, seed=42, raw=raw.tolist()))
