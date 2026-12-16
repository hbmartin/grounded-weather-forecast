"""Blender registry: method_id -> factory. Factories, never instances —
the backtest engine constructs a fresh blender per fold (a leakage defense)."""

from collections.abc import Callable

from grounded_weather_forecast.contracts import (
    PRECIP_AMOUNTS,
    Blender,
    Product,
    TargetKind,
    VariableSpec,
)

type BlenderFactory = Callable[[], Blender]

_REGISTRY: dict[str, BlenderFactory] = {}
# Methods restricted to specific variables (a PoP calibrator, a precip
# distribution head) are simply never fitted off-scope; the engine and
# serving already consult supports_product per (product, variable) pair.
_VARIABLE_SCOPE: dict[str, frozenset[str]] = {}
# Methods withheld from precipitation amounts. Most shift an amount by an
# additive bias, which turns a dry consensus into rain. Grounded blends correct
# amounts by a ratio instead (``fit_ratio``), which ignores both the free slope
# and the intercept rule, so the affine and median variants would only
# duplicate ``grounded_equal_weight`` bit for bit.
_WITHHELD_FOR_AMOUNTS = frozenset(
    {
        "affine_equal_weight",
        "conformal_ewma",
        "ewma_daily10_equal_weight",
        "ewma_daily40_equal_weight",
        "ewma_grounded_equal_weight",
        "ewma_inverse_mae",
        "grounded_median_equal_weight",
        "harmonic_grounded_equal_weight",
    }
)


class UnknownMethodError(KeyError):
    """No blender is registered under the requested method_id."""


def register(
    method_id: str,
    factory: BlenderFactory,
    *,
    variables: frozenset[str] | None = None,
) -> None:
    if method_id in _REGISTRY:
        msg = f"method_id already registered: {method_id!r}"
        raise ValueError(msg)
    _REGISTRY[method_id] = factory
    if variables is not None:
        _VARIABLE_SCOPE[method_id] = variables


def get_factory(method_id: str) -> BlenderFactory:
    try:
        return _REGISTRY[method_id]
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        msg = f"unknown method {method_id!r}; available: {available}"
        raise UnknownMethodError(msg) from exc


def available_methods() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def supports_product(
    method_id: str, product: Product, variable: VariableSpec | None = None
) -> bool:
    """Whether a method's feature assumptions match the product contract."""
    hourly_only = method_id == "persistence" or method_id.startswith("anchored_")
    if product is Product.DAILY and hourly_only:
        return False
    if variable is None:
        return True
    scope = _VARIABLE_SCOPE.get(method_id)
    if scope is not None and variable.name not in scope:
        return False
    if variable.name in PRECIP_AMOUNTS and method_id in _WITHHELD_FOR_AMOUNTS:
        return False
    if variable.name in {"precip_mm", "pop"} and hourly_only:
        return False
    if variable.kind is TargetKind.PROBABILITY:
        return not _quantile_point_head(method_id)
    # Gaussian/isotonic distribution heads make no sense for zero-inflated
    # precipitation; a dedicated occurrence/amount split owns those
    # (improvement plan section 4 P2).
    distributional = method_id in {"emos", "idr"}
    skewed = variable.name in {"precip_mm", "precip_sum_mm"}
    return not (distributional and skewed)


def _quantile_point_head(method_id: str) -> bool:
    """A head whose point is a distribution's median, or an interval wrapper.

    A probability point must be a mean, Brier's optimum: the median of a
    wet/dry outcome distribution is 0 or 1. EMOS and IDR are distributional,
    ``gbm_quantile`` serves its q50, and the conformal wrappers only add
    intervals, which carry no meaning around a probability.
    """
    return method_id in {"emos", "gbm_quantile"} or method_id.startswith(
        ("idr", "conformal_")
    )
