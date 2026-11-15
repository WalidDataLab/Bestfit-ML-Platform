"""Model specification shared by the classification and regression registries."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    factory: Callable[..., Any]          # factory(random_state, n_jobs, **options) -> estimator
    family: str                          # linear | tree | ensemble | kernel | neighbors
    needs_scaling: bool = False          # distance / gradient based models need scaled inputs
    requires_dense: bool = False         # estimator cannot consume scipy sparse matrices
    param_grid: Dict[str, List[Any]] = field(default_factory=dict)
    note: str = ""

    def build(self, random_state: int = 42, n_jobs: int = 1, **options):
        return self.factory(random_state=random_state, n_jobs=n_jobs, **options)


def resolve_specs(registry: Dict[str, ModelSpec], keys: list[str] | None) -> list[ModelSpec]:
    """Return the enabled specs, validating the requested keys."""
    if keys is None:
        return list(registry.values())
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise ValueError(f"Unknown or unsuitable algorithms for this problem type: {unknown}. "
                         f"Available: {list(registry)}")
    if not keys:
        raise ValueError("At least one algorithm must be enabled.")
    return [registry[k] for k in dict.fromkeys(keys)]
