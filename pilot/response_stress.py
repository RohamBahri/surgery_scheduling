"""Evaluate frozen displays under altered actual responses; never refit."""
from pilot import experiment as exp
from pilot import policy_training as training


def stress_settings(scenarios):
    for nominal in [(.5, 30.), (.8, 60.), (.8, 90.)]:
        if nominal not in scenarios:
            continue
        alpha, h = nominal
        if nominal == (.8, 90.):
            settings = [("adoption_0.6", .6, h), ("adoption_1", 1., h)]
        else:
            settings = [(f"adoption_{a:g}", a, h)
                        for a in sorted({0., .2, .4, .6, .8, 1., alpha})]
            settings += [("lower_credibility", alpha, h/2),
                         ("combined", alpha-.2, h/2)]
        yield nominal, settings


def stress(ctx, X, args):
    cache = training.PlannerCache(args.out, args.cores, args.plan_seconds)
    written = False
    for nominal, settings in stress_settings(args.scenarios):
        scores, displays = exp.frozen_displays(ctx, X, args, nominal)
        keep = set(exp.LEARNED) | {"BOOKED", "HINDSIGHT"}
        scores = {m: d for m,d in scores.items() if m in keep}
        displays = {m: d for m,d in displays.items() if m in keep}
        for label, a, actual_h in settings:
            rows, _, _ = exp.evaluation_rows(ctx, args, nominal, scores, displays,
                                (a, actual_h), cache, label=label, detailed=False)
            exp.write_rows(args.out/"stress_component_results.csv", rows, append=written)
            written = True
