"""The source set and feature columns of each product's current live matrix.

Evidence produced on an earlier dataset build stays usable when the matrix it
was scored on had the same shape: identical sources and identical feature
columns. Approvals and the live score pools both compare against this
signature, so it lives in one place.
"""

from collections.abc import Mapping

import polars as pl

from grounded_weather_forecast.config import Config

type ProductSignature = tuple[frozenset[str], tuple[str, ...]]


def product_signatures(
    config: Config, matrices: Mapping[str, pl.DataFrame] | None = None
) -> dict[str, ProductSignature]:
    """Signatures for ``hourly``/``daily`` (and ``minutely``, sharing hourly's).

    ``matrices`` supplies in-memory frames; otherwise the persisted live
    matrices' schemas are read. A product whose matrix is missing has no
    signature, and one whose schema cannot be read has an empty one, which
    matches no recorded evaluation.
    """
    from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415 -- matrix imports config-heavy builders
        matrix_feature_columns,
        matrix_path,
        matrix_sources,
    )

    signatures: dict[str, ProductSignature] = {}
    for product in ("hourly", "daily"):
        frame = (matrices or {}).get(product)
        if frame is None:
            path = matrix_path(config.dataset.dir, product, "live")
            if path.exists():
                try:
                    with path.open("rb") as handle:
                        frame = pl.DataFrame(schema=pl.read_parquet_schema(handle))
                except (OSError, pl.exceptions.PolarsError):
                    signatures[product] = (frozenset(), ())
                    continue
        if frame is not None:
            signatures[product] = (
                frozenset(matrix_sources(frame)),
                matrix_feature_columns(frame),
            )
    if "hourly" in signatures:
        signatures["minutely"] = signatures["hourly"]
    return signatures
