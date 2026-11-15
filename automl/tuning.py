"""Optional hyper-parameter optimisation (grid or randomised search).

The search only ever sees the training set: validation and test rows are
never passed to this module.
"""
from __future__ import annotations

import time
from math import prod

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from .utils import to_jsonable


def tune_pipeline(pipeline, param_grid: dict, X_train, y_train, scorer, cv, strategy: str = "random",
                  n_iter: int = 10, random_state: int = 42, n_jobs: int = 1) -> dict:
    if not param_grid:
        raise ValueError("This algorithm has no search space defined.")
    grid_size = prod(len(v) for v in param_grid.values())
    if strategy == "grid":
        search = GridSearchCV(pipeline, param_grid, scoring=scorer, cv=cv, n_jobs=n_jobs, refit=False,
                              error_score="raise")
        n_candidates = grid_size
    else:
        n_candidates = min(n_iter, grid_size)
        search = RandomizedSearchCV(pipeline, param_grid, n_iter=n_candidates, scoring=scorer, cv=cv,
                                    n_jobs=n_jobs, refit=False, random_state=random_state, error_score="raise")
    start = time.perf_counter()
    search.fit(X_train, y_train)
    duration = time.perf_counter() - start
    return to_jsonable({
        "strategy": strategy, "n_candidates": n_candidates, "search_space": param_grid,
        "search_space_size": grid_size, "best_params": search.best_params_,
        "best_search_score": float(search.best_score_), "tuning_duration_s": round(duration, 4),
    }) | {"best_params_raw": search.best_params_}
