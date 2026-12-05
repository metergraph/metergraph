"""Gateway offers: every catalog model a supplied AI Gateway list carries,
projected onto the model registry without a registry entry per model.

The projection is pure. It reads its arguments only, performs no I/O and
changes none of them; the caller supplies and refreshes the Gateway list. See
``core/docs/gateway-offers.md``."""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .catalog import GENERATIVE, ResolvedPrice
from .loader import LoadedCatalog
from .models import (
    OFFER_GROUP_CREDENTIALS,
    OFFER_GROUP_PROVIDERS,
    OFFER_GROUP_PROFILES,
    ROUTE_PROVIDER_CHANNELS,
    ModelDefinition,
    ModelRegistry,
    ModelRoute,
    OfferGroup,
)


GATEWAY_OFFER_GROUP = "gateway"
GATEWAY_PROVIDER = OFFER_GROUP_PROVIDERS[GATEWAY_OFFER_GROUP]
GATEWAY_CHANNEL = ROUTE_PROVIDER_CHANNELS[GATEWAY_PROVIDER]
GATEWAY_PROFILE = OFFER_GROUP_PROFILES[GATEWAY_OFFER_GROUP]
GATEWAY_EXCLUSION_REASONS = (
    "invalid_entry",
    "not_language",
    "not_text_output",
    "ambiguous_identity",
    "not_in_catalog",
    "no_effective_price",
    "not_generative",
    "not_in_gateway",
)
_UNSTATED = object()


@dataclass(frozen=True, slots=True)
class GatewayOffer:
    """A Gateway route offered at the projection's time: a static registry
    route (``origin`` ``static``) or one the projection added
    (``projected``), with the catalog price it resolves to and the Gateway's
    public facts about the model."""

    route: ModelRoute
    origin: str
    gateway_id: str
    canonical_id: str
    price: ResolvedPrice
    gateway_name: str | None = None
    gateway_owned_by: str | None = None
    gateway_released: date | None = None


@dataclass(frozen=True, slots=True)
class GatewayExclusion:
    """Why a Gateway entry, or a static Gateway route, is not offered; one of
    ``GATEWAY_EXCLUSION_REASONS``."""

    reason: str
    gateway_id: str | None
    canonical_id: str | None = None
    route_key: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class GatewayProjection:
    """The base registry plus projected Gateway routes, the offers and
    exclusions, and the inputs they were derived from."""

    registry: ModelRegistry
    offers: tuple[GatewayOffer, ...]
    exclusions: tuple[GatewayExclusion, ...]
    at: datetime
    base_registry_version: str
    catalog_version: str
    catalog_content_hash: str


def _entries(gateway_models: Any) -> tuple[Any, ...]:
    """The Gateway list's entries, from the parsed ``/v1/models`` document
    or its ``data`` list."""
    if isinstance(gateway_models, Mapping):
        gateway_models = gateway_models.get("data")
    if isinstance(gateway_models, (str, bytes)) or not isinstance(
        gateway_models, Iterable
    ):
        raise TypeError(
            "gateway_models must be the parsed Gateway models document or its data list"
        )
    return tuple(gateway_models)


def _entry_id(entry: Any) -> str | None:
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("id")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _output_modalities(entry: Mapping[str, Any]) -> Any:
    """The entry's declared output modalities, lowercased; ``_UNSTATED``
    when an older entry declares none, so its ``type`` alone decides as the
    Gateway extractor does; or None when the declaration is unreadable."""
    modalities = entry.get("modalities")
    if modalities is None:
        return _UNSTATED
    if not isinstance(modalities, Mapping):
        return None
    output = modalities.get("output")
    if output is None:
        return _UNSTATED
    # The Gateway document is JSON: the declaration is an array of strings.
    if not isinstance(output, list) or not all(isinstance(value, str) for value in output):
        return None
    return frozenset(value.strip().lower() for value in output)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _released(value: Any) -> date | None:
    """A Gateway ``released`` value, Unix seconds, as a UTC calendar day."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc).date()
    except (OverflowError, OSError, ValueError):
        return None


def _gateway_spellings(catalog: LoadedCatalog) -> dict[str, set[str]]:
    """Each lowercased Gateway-channel alias spelling and the canonical ids
    of the catalog models that carry it, under any provider and at any date,
    as ``validate_model_registry`` matches a route's model id."""
    spellings: dict[str, set[str]] = {}
    for entry in catalog.document.get("models", []):
        if not isinstance(entry, Mapping):
            continue
        for alias in entry.get("aliases") or []:
            if isinstance(alias, Mapping) and alias.get("channel") == GATEWAY_CHANNEL:
                spelling = str(alias.get("alias", "")).strip().lower()
                spellings.setdefault(spelling, set()).add(str(entry.get("canonical_id")))
    return spellings


def project_gateway_offers(
    registry: ModelRegistry,
    catalog: LoadedCatalog,
    gateway_models: Any,
    *,
    at: datetime,
) -> GatewayProjection:
    """Offer every language model in ``gateway_models`` whose exact Gateway
    id the catalog resolves on the Gateway channel with a price in effect at
    ``at``. The result's ``registry`` is a new registry: the input registry
    extended with a route for each offered model it lacks, and its gateway
    offer group extended with every offered route. The input ``registry`` is
    never modified; a caller that wants only the curated routes keeps using
    it."""
    entries = _entries(gateway_models)
    spellings = _gateway_spellings(catalog)
    counts = Counter(
        entry_id.lower()
        for entry_id in (_entry_id(entry) for entry in entries)
        if entry_id is not None
    )
    static_by_model_id = {
        route.model_id.lower(): route
        for route in registry.routes.values()
        if route.provider == GATEWAY_PROVIDER
    }
    base_group = registry.offer_groups.get(GATEWAY_OFFER_GROUP)
    offered_static = set(base_group.route_ids) if base_group is not None else set()
    # A route id is unique within an execution profile, not across them.
    taken_ids = {
        route.id
        for route in registry.routes.values()
        if GATEWAY_PROFILE in route.execution_profiles
    }

    models: dict[str, ModelDefinition] = dict(registry.models)
    routes: dict[str, ModelRoute] = dict(registry.routes)
    # Projected route keys, for the execution profile; and every offered key
    # the base gateway group lacks, static or projected, for the group.
    added: list[str] = []
    grouped: list[str] = []
    offers: list[GatewayOffer] = []
    exclusions: list[GatewayExclusion] = []
    seen: set[str] = set()

    for entry in entries:
        gateway_id = _entry_id(entry)
        if gateway_id is None:
            exclusions.append(GatewayExclusion("invalid_entry", None))
            continue
        key = gateway_id.lower()
        seen.add(key)
        if counts[key] > 1:
            exclusions.append(GatewayExclusion(
                "ambiguous_identity", gateway_id,
                detail="the Gateway list carries this id more than once",
            ))
            continue
        if entry.get("type") != "language":
            exclusions.append(GatewayExclusion("not_language", gateway_id))
            continue
        output = _output_modalities(entry)
        if output is None:
            exclusions.append(GatewayExclusion(
                "invalid_entry", gateway_id,
                detail="modalities.output is not a list of strings",
            ))
            continue
        if output is not _UNSTATED and "text" not in output:
            exclusions.append(GatewayExclusion(
                "not_text_output", gateway_id,
                detail="output modalities: " + ", ".join(sorted(output)),
            ))
            continue
        spellers = spellings.get(key, set())
        resolved = catalog.snapshot.resolve_price(
            model=gateway_id, channel=GATEWAY_CHANNEL, at=at
        )
        if resolved is None or resolved.ended:
            if spellers:
                exclusions.append(GatewayExclusion(
                    "no_effective_price", gateway_id,
                    canonical_id=next(iter(spellers)) if len(spellers) == 1 else None,
                    detail="the price has ended" if resolved is not None else None,
                ))
            else:
                exclusions.append(GatewayExclusion("not_in_catalog", gateway_id))
            continue
        canonical_id = resolved.canonical_model
        if canonical_id not in spellers:
            exclusions.append(GatewayExclusion(
                "ambiguous_identity" if spellers else "not_in_catalog",
                gateway_id,
                canonical_id=canonical_id,
                detail=f"resolves to {canonical_id}, which has no Gateway alias "
                "spelling this id",
            ))
            continue
        if resolved.model_class != GENERATIVE:
            exclusions.append(GatewayExclusion(
                "not_generative", gateway_id, canonical_id=canonical_id,
                detail=f"model class {resolved.model_class}",
            ))
            continue
        facts = {
            "gateway_name": _text(entry.get("name")),
            "gateway_owned_by": _text(entry.get("owned_by")),
            "gateway_released": _released(entry.get("released")),
        }
        static = static_by_model_id.get(key)
        if static is not None:
            if static.canonical_id != canonical_id:
                exclusions.append(GatewayExclusion(
                    "ambiguous_identity", gateway_id, canonical_id=canonical_id,
                    route_key=static.key,
                    detail=f"static route names {static.canonical_id}",
                ))
            elif GATEWAY_PROFILE not in static.execution_profiles:
                exclusions.append(GatewayExclusion(
                    "ambiguous_identity", gateway_id, canonical_id=canonical_id,
                    route_key=static.key,
                    detail=f"static route is outside the {GATEWAY_PROFILE} "
                    "execution profile",
                ))
            else:
                # Base offer-group membership is curation, not a deny list:
                # a static route the base group leaves out is still offered.
                if static.key not in offered_static:
                    grouped.append(static.key)
                offers.append(GatewayOffer(
                    static, "static", gateway_id, canonical_id, resolved, **facts
                ))
            continue
        route_key = f"{GATEWAY_PROFILE}:{gateway_id}"
        if route_key in routes or gateway_id in taken_ids:
            exclusions.append(GatewayExclusion(
                "ambiguous_identity", gateway_id, canonical_id=canonical_id,
                route_key=route_key,
                detail="the projected route key or id is already used",
            ))
            continue
        model = models.get(canonical_id)
        if model is None:
            model = ModelDefinition(
                canonical_id=canonical_id,
                display_name=facts["gateway_name"] or canonical_id,
                publisher=canonical_id.split("/", 1)[0],
                routes=(),
                released=facts["gateway_released"],
                model_class=resolved.model_class,
            )
        route = ModelRoute(
            key=route_key,
            id=gateway_id,
            canonical_id=canonical_id,
            display_name=model.display_name,
            provider=GATEWAY_PROVIDER,
            model_id=gateway_id,
            pricing_channel=GATEWAY_CHANNEL,
            execution_profiles=(GATEWAY_PROFILE,),
        )
        models[canonical_id] = dataclasses.replace(
            model, routes=model.routes + (route,)
        )
        routes[route_key] = route
        taken_ids.add(gateway_id)
        added.append(route_key)
        grouped.append(route_key)
        offers.append(GatewayOffer(
            route, "projected", gateway_id, canonical_id, resolved, **facts
        ))

    for route in sorted(static_by_model_id.values(), key=lambda item: item.key):
        if route.model_id.lower() not in seen:
            exclusions.append(GatewayExclusion(
                "not_in_gateway", route.model_id,
                canonical_id=route.canonical_id, route_key=route.key,
            ))

    execution_profiles = dict(registry.execution_profiles)
    offer_groups = dict(registry.offer_groups)
    if added:
        execution_profiles[GATEWAY_PROFILE] = tuple(
            execution_profiles.get(GATEWAY_PROFILE, ())
        ) + tuple(added)
    if grouped:
        offer_groups[GATEWAY_OFFER_GROUP] = OfferGroup(
            id=GATEWAY_OFFER_GROUP,
            credential=OFFER_GROUP_CREDENTIALS[GATEWAY_OFFER_GROUP],
            route_ids=(base_group.route_ids if base_group is not None else ())
            + tuple(grouped),
        )
    projected = ModelRegistry(
        version=registry.version,
        models=MappingProxyType(models),
        routes=MappingProxyType(routes),
        execution_profiles=MappingProxyType(execution_profiles),
        offer_groups=MappingProxyType(offer_groups),
        training_policy_defaults=registry.training_policy_defaults,
    )
    return GatewayProjection(
        registry=projected,
        offers=tuple(offers),
        exclusions=tuple(exclusions),
        at=at,
        base_registry_version=registry.version,
        catalog_version=catalog.version,
        catalog_content_hash=catalog.content_hash,
    )
