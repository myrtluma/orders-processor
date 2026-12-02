"""One dispatcher; algorithm-specific settings only."""

import dspy
from app.optimization.metric import metric, feedback_metric


def compile_program(name, student, train, validation, lm, config):
    settings = dict(config[name])
    seed = config["seed"]
    if name == "gepa":
        optimizer = dspy.GEPA(
            metric=feedback_metric,
            reflection_lm=lm,
            seed=seed,
            num_threads=1,
            **settings,
        )
        return optimizer.compile(student, trainset=train, valset=validation)
    if name == "miprov2":
        trials = settings.pop("num_trials")
        minibatch_size = settings.pop("minibatch_size")
        optimizer = dspy.MIPROv2(
            metric=metric,
            prompt_model=lm,
            task_model=lm,
            auto=None,
            seed=seed,
            num_threads=1,
            **settings,
        )
        return optimizer.compile(
            student,
            trainset=train,
            valset=validation,
            num_trials=trials,
            minibatch=True,
            minibatch_size=minibatch_size,
            requires_permission_to_run=False,
        )
    if name == "simba":
        optimizer = dspy.SIMBA(metric=metric, num_threads=1, **settings)
        return optimizer.compile(student, trainset=train, seed=seed)
    raise ValueError(f"Неизвестный оптимизатор: {name}")
