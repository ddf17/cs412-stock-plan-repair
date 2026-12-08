"""Tune on expanding training weeks, compare on validation, freeze, then test."""
from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .classifier import RepairClassifier, load_classifier
from .classifier_data import SPLITS, TARGETS, align, assign_splits, week_folds
from .config import LABEL_NO_ACTION
from .features import FEATURES, GROUPS, IDS, SCHEMA_VERSION, read_csv

SEED = 0
# Insertion order is also the deterministic tie-break.
GRID = {
    "majority": [{}],
    "decision_tree": [{"max_depth": d} for d in (3, 5, 8)],
    "gaussian_nb": [{}],
    "knn": [{"n_neighbors": k} for k in (3, 5, 9)],
    "random_forest": [{"max_depth": d} for d in (5, 10, None)],
}
SUBSETS = {
    "all": FEATURES,
    **GROUPS,
    **{f"without_{group}": tuple(c for c in FEATURES if c not in cols)
       for group, cols in GROUPS.items()},
}


def fit_model(method, params, columns, train, dataset):
    columns = tuple(c for c in columns if train[c].notna().any())
    if not columns:
        return None, "no observed training features"
    if method == "knn" and params["n_neighbors"] > len(train):
        return None, "fewer training rows than k"
    if method == "gaussian_nb" and train[list(columns)].nunique().max() <= 1:
        return None, "zero variance in every training feature"
    estimators = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "decision_tree": DecisionTreeClassifier(random_state=SEED),
        "gaussian_nb": GaussianNB(),
        "knn": KNeighborsClassifier(n_jobs=1),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
    }
    steps = [("median", SimpleImputer(strategy="median"))]
    if method == "knn":
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimators[method].set_params(**params)))
    pipeline = Pipeline(steps).fit(train[list(columns)], train.label)
    return RepairClassifier(pipeline, columns, method, dataset, SCHEMA_VERSION), "ok"


def macro_f1(y, prediction):
    return f1_score(y, prediction, labels=TARGETS, average="macro", zero_division=0)


def tune(method, folds, dataset, records):
    best, best_score = None, -1
    for params in GRID[method]:
        scores = []
        for index, (train, validation) in enumerate(folds, start=1):
            model, status = fit_model(method, params, FEATURES, train, dataset)
            score = None
            if model is not None:
                score = macro_f1(validation.label, model.predict_frame(validation))
                scores.append(score)
            records.append(dict(method=method, params=json.dumps(params), fold=index, status=status,
                                macro_f1=score, columns=",".join(model.columns) if model else ""))
        if len(scores) == len(folds) and sum(scores) / len(scores) > best_score:
            best, best_score = params, sum(scores) / len(scores)
    return best, best_score if best is not None else None


def measure(frame, model, stage, subset, details, matrices):
    pred = model.predict_frame(frame)
    key = dict(stage=stage, method=model.method, subset=subset)
    precision, recall, f1, support = precision_recall_fscore_support(
        frame.label, pred, labels=TARGETS, zero_division=0)
    counts = confusion_matrix(frame.label, pred, labels=TARGETS)
    for i, target in enumerate(TARGETS):
        details.append(dict(**key, label=target, support=support[i], precision=precision[i],
                            recall=recall[i], f1=f1[i], absent=bool(support[i] == 0)))
        matrices.append(dict(**key, actual=target, **dict(zip(TARGETS, counts[i]))))
    return macro_f1(frame.label, pred), pred


def error_examples(frame, pred):
    """Earliest example for each observed error direction, with its frequency."""
    cols = [*IDS, "label", "original_violations", *FEATURES]
    if "any_timeout" in frame:
        cols.append("any_timeout")
    errors = frame[cols].copy()
    errors["predicted"] = pred
    errors = errors[errors.predicted.ne(errors.label)]
    errors["pair_count"] = errors.groupby(["label", "predicted"]).episode_id.transform("size")
    return errors.drop_duplicates(["label", "predicted"])


def plot_ablation(table, dataset, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    labels = table.subset.str.replace("_", " ")
    ax.barh(labels, table.macro_f1, color="#356888")
    for i, score in enumerate(table.macro_f1):
        label = f"{score:.3f}" if pd.notna(score) else "N/A"
        ax.text(score + 0.015 if pd.notna(score) else 0.015, i, label, va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.12), xlabel="Validation macro-F1 (four target classes)",
           title=f"{dataset.title()} · {table.method.iloc[0]} feature ablation")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def run(features_path, labels_path, out, toy=False):
    dataset = "toy" if toy else "formal"
    data = assign_splits(align(read_csv(features_path), read_csv(labels_path)), toy)
    invalid = data[data.label.ne(LABEL_NO_ACTION)]
    train, validation, test = [invalid[invalid.split.eq(s)] for s in SPLITS]
    if validation.empty or test.empty:
        raise ValueError("Validation and test each require at least one invalid episode")
    folds = week_folds(train)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text())["dataset"] != dataset:
        raise ValueError("Choose separate output directories for toy and formal runs")
    data[[*IDS, "week", "source_split", "original_valid"]].to_csv(out / "split_audit.csv", index=False)
    fold_rows = [dict(fold=i, role=role, week=week, invalid_episodes=n)
                 for i, fold in enumerate(folds, 1)
                 for role, frame in zip(("fit", "validate"), fold)
                 for week, n in frame.week.value_counts().sort_index().items()]
    pd.DataFrame(fold_rows).to_csv(out / "cv_weeks.csv", index=False)

    cv, comparisons, details, matrices = [], [], [], []
    models = {}
    best_method, best_score = None, -1
    for method in GRID:
        params, cv_score = tune(method, folds, dataset, cv)
        row = dict(method=method, params=json.dumps(params), cv_macro_f1=cv_score,
                   validation_macro_f1=None, status="no feasible three-fold setting")
        if params is not None:
            model, status = fit_model(method, params, FEATURES, train, dataset)
            if model is None:
                raise ValueError(f"Full training fit failed for {method}: {status}")
            score, _ = measure(validation, model, "validation_comparison", "all", details, matrices)
            row.update(validation_macro_f1=score, status="ok")
            models[method] = (params, model)
            if score > best_score:
                best_method, best_score = method, score
        comparisons.append(row)
    pd.DataFrame(cv).to_csv(out / "cv_scores.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "model_comparison.csv", index=False)
    if best_method is None:
        raise ValueError("No method could be fitted on all training folds")

    if "decision_tree" in models:
        tree = models["decision_tree"][1]
        estimator = tree.pipeline.named_steps["model"]
        rules = export_text(estimator, feature_names=list(tree.columns), decimals=6)
        (out / "tree_rules.txt").write_text(
            f"{dataset} | train-fitted decision tree | {models['decision_tree'][0]}\n"
            f"Class order: {list(estimator.classes_)}\n{rules}", encoding="utf-8")

    params, all_model = models[best_method]
    ablations = []
    winner, best_subset, best_score = all_model, "all", -1
    for subset, columns in SUBSETS.items():
        model, status = (all_model, "ok") if subset == "all" else fit_model(
            best_method, params, columns, train, dataset)
        score = None
        if model is not None:
            score, _ = measure(validation, model, "validation_ablation", subset, details, matrices)
            if score > best_score:
                winner, best_subset, best_score = model, subset, score
        ablations.append(dict(method=best_method, subset=subset, status=status, macro_f1=score,
                              columns=",".join(model.columns) if model else ""))
    ablations = pd.DataFrame(ablations)
    ablations.to_csv(out / "ablation.csv", index=False)
    plot_ablation(ablations, dataset, out / "ablation.png")

    # Freeze the train-only fit and its feature order before the single test evaluation.
    path = out / "classifier.joblib"
    joblib.dump(winner, path, compress=3)
    frozen = load_classifier(path)
    score, test_pred = measure(test, frozen, "test", best_subset, details, matrices)
    test[[*IDS, "label"]].assign(predicted=test_pred).to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(details).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(matrices).to_csv(out / "confusion_matrices.csv", index=False)
    pd.concat([error_examples(validation, frozen.predict_frame(validation)),
               error_examples(test, test_pred)]).to_csv(out / "error_examples.csv", index=False)
    counts = pd.crosstab(data.split, data.label).reindex(index=SPLITS, columns=[*TARGETS, LABEL_NO_ACTION],
                                                        fill_value=0)
    counts.insert(0, "weeks", data.groupby("split").week.nunique())
    counts.to_csv(out / "split_counts.csv")
    missing = [c for c in TARGETS if not counts.at["test", c]]
    summary = dict(dataset=dataset, seed=SEED, method=best_method, params=params, subset=best_subset,
                   columns=list(winner.columns), schema_version=SCHEMA_VERSION, target_order=TARGETS,
                   validation_macro_f1=best_score, test_macro_f1=score, missing_test_classes=missing,
                   invalid_counts={s: int(invalid.split.eq(s).sum()) for s in SPLITS},
                   label_time_limit_s=float(data.time_limit_s.iloc[0]) if "time_limit_s" in data else None,
                   python=platform.python_version(), packages={p: version(p) for p in (
                       "scikit-learn", "joblib", "numpy", "scipy", "pandas", "ortools", "matplotlib")})
    manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not toy:
        baseline = comparisons[0]["validation_macro_f1"]
        test_support = ", ".join(f"{target} {counts.at['test', target]}" for target in TARGETS)
        text = (f"Of {len(data)} episodes, {len(invalid)} had invalid original plans. The chronological "
                f"training, validation and test sets contained {len(train)}, {len(validation)} "
                f"and {len(test)} invalid episodes. With all available features, {best_method} "
                f"scored {max(r['validation_macro_f1'] for r in comparisons if r['status'] == 'ok'):.3f} "
                f"validation macro-F1 and the majority baseline scored {baseline:.3f}. "
                f"The selected feature set ({best_subset}) scored {best_score:.3f} on validation. "
                f"The frozen classifier scored {score:.3f} on the held-out test weeks. "
                f"Test support was {test_support}. Macro-F1 averages all four targets, assigning "
                "zero F1 to a class with no actual or predicted cases.\n")
        (out / "results.md").write_text(text, encoding="utf-8")
    print(f"{dataset.upper()} | {len(invalid)} invalid | {best_method} ({best_subset}) | {path}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--toy", action="store_true", help="Assign illustrative splits to toy-only episodes")
    args = parser.parse_args(argv)
    run(args.features, args.labels, args.out, args.toy)


if __name__ == "__main__":
    main()
