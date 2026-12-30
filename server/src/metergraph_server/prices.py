"""Server-side loader that resolves environment config and delegates to core.

The catalog data and parsing/pricing implementation live in ``metergraph_core``.
This module resolves the server's ``MG_PRICES_PATH`` and ``MG_REGION``
configuration and passes them to ``metergraph_core.load_catalog``.
"""

import os
from pathlib import Path

from metergraph_core import LoadedCatalog, load_catalog

__all__ = ["load_identity"]


def load_identity(
    path: str | Path | None = None, *, region: str | None = None
) -> LoadedCatalog:
    """Load the catalog, applying server environment configuration.

    ``MG_PRICES_PATH`` selects an alternate catalog file and ``MG_REGION``
    selects the pricing region. Explicit arguments take precedence over the
    environment. Core itself never reads these variables.
    """

    resolved_path = path if path is not None else (os.environ.get("MG_PRICES_PATH") or None)
    resolved_region = (
        region if region is not None else (os.environ.get("MG_REGION") or "global")
    )
    return load_catalog(resolved_path, region=resolved_region)
