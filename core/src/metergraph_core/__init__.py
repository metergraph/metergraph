"""Reusable MeterGraph catalog and deterministic token-cost pricing core."""

from .catalog import (
    DECISION,
    DEFAULT_MODEL_CLASS,
    GENERATIVE,
    MODEL_CLASSES,
    CostComponents,
    Alias,
    CatalogSnapshot,
    CostResult,
    ModelUsage,
    Price,
    PriceResult,
    PricingWarning,
    ResolvedPrice,
    counts_cache_read_in_input,
    direct_channel_for_provider,
    normalize_provider,
)
from .billing import (
    Dispute,
    BillingDecision,
    GatewayBillingEvidence,
    normalize_gateway_evidence,
    resolve_billing,
)
from .families import ModelFamily
from .loader import (
    CATALOG_PATH_ENV,
    parse_disputes,
    CatalogError,
    LoadedCatalog,
    load_catalog,
    load_catalog_document,
    parse_catalog,
    parse_retrieval,
)
from .catalogs import Catalogs
from .models import (
    TRAINING_ON_CUSTOMER_DATA,
    EffectiveTrainingPolicy,
    ModelDefinition,
    ModelRegistry,
    ModelRegistryError,
    ModelRoute,
    OfferGroup,
    ReleaseDate,
    TrainingPolicy,
    load_model_registry,
    parse_model_registry,
    validate_model_registry,
)
from .retrieval import (
    count_fetch_units,
    count_search_units,
    fetch_operation_for_channel,
    search_operation_for_channel,
    RetrievalCatalog,
    RetrievalCostResult,
    RetrievalPrice,
)
from .catalog_delta import (
    CATALOG_DELTA_SCHEMA_VERSION,
    CatalogDelta,
    CatalogDeltaConflict,
    CatalogDeltaError,
    DeltaConflict,
    PriceRowKey,
    apply_catalog_delta,
    parse_catalog_delta,
)
from .responses import RESPONSE_FORMATS, cost_from_response, response_format
from .extractors import (
    ExtractedRate,
    Extraction,
    extract,
    structural_fingerprint,
)
from .refresh import (
    Escalation,
    Observation,
    RefreshResult,
    discovery_evidence,
    plan_low_risk_refresh,
)
from .sources import (
    SOURCE_REGISTRY_SCHEMA_VERSION,
    LowRiskPolicy,
    PriceSource,
    SourceRegistry,
    SourceRegistryError,
    load_source_registry,
    parse_source_registry,
    validate_source_registry,
)

__all__ = [
    "DECISION",
    "DEFAULT_MODEL_CLASS",
    "GENERATIVE",
    "MODEL_CLASSES",
    "CatalogDelta",
    "CATALOG_DELTA_SCHEMA_VERSION",
    "CatalogDeltaConflict",
    "CatalogDeltaError",
    "DeltaConflict",
    "Escalation",
    "ExtractedRate",
    "Extraction",
    "LowRiskPolicy",
    "Observation",
    "PriceRowKey",
    "PriceSource",
    "RefreshResult",
    "SOURCE_REGISTRY_SCHEMA_VERSION",
    "SourceRegistry",
    "SourceRegistryError",
    "apply_catalog_delta",
    "discovery_evidence",
    "extract",
    "load_source_registry",
    "parse_catalog_delta",
    "parse_source_registry",
    "plan_low_risk_refresh",
    "structural_fingerprint",
    "validate_source_registry",
    "Alias",
    "BillingDecision",
    "CATALOG_PATH_ENV",
    "CatalogError",
    "CatalogSnapshot",
    "CostComponents",
    "CostResult",
    "Dispute",
    "LoadedCatalog",
    "ModelDefinition",
    "ModelFamily",
    "ModelRegistry",
    "ModelRegistryError",
    "ModelRoute",
    "ModelUsage",
    "OfferGroup",
    "ReleaseDate",
    "EffectiveTrainingPolicy",
    "TRAINING_ON_CUSTOMER_DATA",
    "TrainingPolicy",
    "GatewayBillingEvidence",
    "Price",
    "PriceResult",
    "PricingWarning",
    "ResolvedPrice",
    "RetrievalCatalog",
    "RetrievalCostResult",
    "RetrievalPrice",
    "count_fetch_units",
    "count_search_units",
    "cost_from_response",
    "response_format",
    "RESPONSE_FORMATS",
    "counts_cache_read_in_input",
    "direct_channel_for_provider",
    "normalize_provider",
    "Catalogs",
    "load_catalog",
    "load_catalog_document",
    "load_model_registry",
    "normalize_gateway_evidence",
    "parse_catalog",
    "parse_model_registry",
    "parse_disputes",
    "parse_retrieval",
    "resolve_billing",
    "fetch_operation_for_channel",
    "search_operation_for_channel",
    "validate_model_registry",
]

from .calls import (CallCostResult, RetrievalComponent, RetrievalUsage, compose_call_cost,
                    price_call, price_call_from_record, price_call_from_response, response_retrieval_usage)

__all__ += ["CallCostResult", "RetrievalComponent", "RetrievalUsage", "compose_call_cost",
            "price_call", "price_call_from_record", "price_call_from_response", "response_retrieval_usage"]

from .reliability import ModelReliability, classify_model_reliability, classify_recorded_call

__all__ += ["ModelReliability", "classify_model_reliability", "classify_recorded_call"]

from .gateway_offers import (GATEWAY_EXCLUSION_REASONS, GatewayExclusion, GatewayOffer,
                             GatewayProjection, project_gateway_offers)

__all__ += ["GATEWAY_EXCLUSION_REASONS", "GatewayExclusion", "GatewayOffer",
            "GatewayProjection", "project_gateway_offers"]
