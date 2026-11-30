"""Evaluate frozen displays under altered actual responses; never refit."""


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

