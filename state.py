"""
Shared mutable run state.

The original notebook's fitness functions (evaluate_MAE_GEP, ...) work by
closing over bare module-level globals such as `toolbox`, `S_train_list`, `Y`
and `PIML`, which get reassigned before every grid-search cell runs. DEAP
calls `toolbox.evaluate(individual)` with only the individual, so there is no
way to pass extra context through the call signature without changing DEAP
itself.

This module is the faithful equivalent of those notebook globals: one shared
object that model runners update right before each `gep.gep_simple(...)` call,
which the fitness functions read from at call time.
"""


class RunState:
    def __init__(self):
        self.toolbox = None
        self.S_train_list = None
        self.Y = None
        self.PIML = "Default"
        self.phys_train = None
        # Inverse-problem fork only (no notebook/upstream equivalent): set by
        # models.py (via fitness.build_inverse_spec) right alongside
        # S_train_list/Y above, once per model run -- None means "no
        # inversible variables configured", in which case the inverse-aware
        # fitness functions behave exactly like their forward-only originals.
        # See fitness.py's module docstring for the spec's shape.
        self.inverse_spec = None


state = RunState()
