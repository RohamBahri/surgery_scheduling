"""Prepare the one UHN workbook for the retrospective paper experiment.

This script is intentionally specific to the study dataset, not a general ETL framework.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.config import DEFAULT_CONTEXT
from surgery.data import Encoder, build_cohort, split_weeks
from surgery.instances import build_weeks, performed_events


def assemble_components(cohort, events, part):
    rows = cohort.loc[cohort["split"].eq(part)].reset_index(drop=True)
    positions = {int(case_id): i for i, case_id in enumerate(rows.case_id)}
    items = []
    for week in build_weeks(cohort, events, split=part):
        for index, component in enumerate(week.components()):
            case_positions = np.array(
                [positions[int(case_id)] for case_id in component.case_ids], dtype=int
            )
            key = f"{component.group}_{component.monday}_{index}"
            items.append((key, component, case_positions))
    used = np.concatenate([indices for _, _, indices in items])
    if len(used) != len(rows) or len(np.unique(used)) != len(rows):
        raise ValueError(f"{part} components do not partition the cases")
    return rows, items


def make_context(training, evaluation, train_components, test_components):
    encoder = Encoder()
    train_features = encoder.fit_transform(training)
    test_features = encoder.transform(evaluation)
    def arrays(frame, X):
        return dict(booked=frame.booked.to_numpy(float),
                    actual=frame.actual.to_numpy(float),
                    case_id=frame.case_id.to_numpy(int), X=X)
    return dict(fit=arrays(training, train_features),
                held=arrays(evaluation, test_features),
                H=encoder.training_scores[:, [3, 2]].copy(),
                H_eval=encoder._scores(evaluation)[:, [3, 2]].copy(),
                train=train_components, eval=test_components,
                training_frame=training, evaluation_frame=evaluation,
                feature_names=encoder.names)


def prepare(workbook: Path, output: Path, train_fraction=.75):
    train_weeks, test_weeks = split_weeks(train_fraction)
    raw = pd.read_excel(workbook)
    cohort, audit, excluded, quality = build_cohort(raw, train_fraction)
    events = performed_events(raw)
    training, train_components = assemble_components(cohort, events, "train")
    evaluation, test_components = assemble_components(cohort, events, "test")
    context = make_context(training, evaluation, train_components, test_components)
    context["metadata"] = dict(schema="uhn_context", train_fraction=train_fraction,
        train_weeks=[str(d.date()) for d in train_weeks],
        test_weeks=[str(d.date()) for d in test_weeks],
        split_date=str(test_weeks[0].date()),
        workbook_sha256=hashlib.sha256(workbook.read_bytes()).hexdigest(),
        training_cases=len(training), evaluation_cases=len(evaluation),
        training_components=len(train_components), evaluation_components=len(test_components))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        pickle.dump(context, stream, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = context["metadata"]
    audit["counts"] = cohort.groupby(["group", "split"]).size().rename(
        "cases").reset_index().to_dict("records")
    (output.parent / "cohort_audit.json").write_text(
        json.dumps({"metadata": metadata, "audit": audit}, indent=2, default=str))
    excluded.to_csv(output.parent / "excluded_cases.csv", index=False)
    quality.to_csv(output.parent / "data_quality.csv", index=False)
    cohort[["case_id", "group", "date", "surgeon", "procedure", "service",
            "room", "booked", "actual", "split"]].to_csv(
                output.parent / "retained_cases.csv", index=False)
    print(json.dumps(metadata, indent=2))
    return context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--train-fraction", type=float, default=.75)
    args = parser.parse_args()
    prepare(args.workbook, args.out, args.train_fraction)


if __name__ == "__main__":
    main()
