import re
from datetime import date, datetime, time, timezone
from decimal import Decimal

import pytest

import metergraph_core
from metergraph_core import (
    ModelRoute,
    catalog_gateway_routes,
    is_batch_model,
    load_catalog,
    load_catalog_document,
    load_model_registry,
    parse_model_registry,
    validate_model_registry,
)

AT = datetime(2026, 12, 1, tzinfo=timezone.utc)
GATEWAY = "vercel-ai-gateway"
GATEWAY_TERMS = "https://example.com/gateway-terms"
OVERRIDE_TERMS = "https://example.com/model-override-terms"


def _price(channel=GATEWAY, **fields):
    return {
        "channel": channel,
        "region": "global",
        "effective_from": "2026-10-01",
        "input_per_mtok": 1.0,
        "output_per_mtok": 4.0,
        "source_url": "https://example.com/pricing",
        **fields,
    }


def _alias(alias, provider="vercel", channel=GATEWAY, **fields):
    return {"provider": provider, "alias": alias, "channel": channel, **fields}


def _model(canonical_id, aliases, prices, **fields):
    return {
        "canonical_id": canonical_id,
        "publisher": canonical_id.split("/", 1)[0],
        "aliases": aliases,
        "prices": prices,
        **fields,
    }


def catalog_document():
    return {
        "version": "2026-11-01",
        "currency": "USD",
        "pricing_verified_at": "2026-11-01",
        "models": [
            # A second Gateway spelling of a registered Gateway model.
            _model(
                "example/static-model",
                [_alias("example/static-model"), _alias("example/static-model-latest")],
                [_price()],
            ),
            _model("example/curated-out", [_alias("example/curated-out")], [_price()]),
            _model(
                "example/stale-static",
                [_alias("example/stale-static")],
                [_price(effective_to="2026-11-15")],
            ),
            _model(
                "example/registered",
                [_alias("registered-direct", provider="openai", channel="openai-api"),
                 _alias("example/registered")],
                [_price("openai-api"), _price(input_per_mtok=1.5)],
            ),
            _model("example/new-model", [_alias("example/new-model")], [_price(input_per_mtok=0.25)]),
            # Only the publisher's alias names it on the Gateway channel.
            _model(
                "example/publisher-alias",
                [_alias("example/publisher-alias-v1", provider="example")],
                [_price()],
            ),
            # The same spelling under two providers yields one route.
            _model(
                "example/dual-alias",
                [_alias("example/dual-alias"), _alias("example/dual-alias", provider="example")],
                [_price()],
            ),
            _model(
                "example/unpriced",
                [_alias("unpriced-direct", provider="openai", channel="openai-api"),
                 _alias("example/unpriced")],
                [_price("openai-api")],
            ),
            _model(
                "example/discontinued",
                [_alias("example/discontinued")],
                [_price(effective_to="2026-11-15")],
            ),
            _model(
                "example/future",
                [_alias("example/future")],
                [_price(effective_from="2027-01-01")],
            ),
            _model(
                "example/ended-alias",
                [_alias(
                    "example/ended-alias", effective_to="2026-11-15",
                    source_url="https://example.com/pricing",
                )],
                [_price()],
            ),
            _model(
                "example/decision", [_alias("example/decision")], [_price()],
                model_class="decision",
            ),
            # Priced spellings for observed traffic that are not Gateway ids.
            _model(
                "example/non-wire",
                [
                    _alias("non-wire-bare"),
                    _alias("example/models/non-wire"),
                    _alias("example/non-wire:tagged"),
                ],
                [_price()],
            ),
            # First priced after the registry's version date, before AT.
            _model(
                "example/late-priced",
                [_alias("example/late-priced")],
                [_price(effective_from="2026-11-20")],
            ),
        ],
    }


def _gateway_route(model_id, **fields):
    return {
        "key": f"default:{model_id}",
        "id": model_id,
        "provider": "vercel",
        "model_id": model_id,
        "pricing_channel": GATEWAY,
        "execution_profiles": ["default"],
        **fields,
    }


def registry_document(provider_defaults=True):
    document = {
        "version": "2026-11-01",
        "models": [
            {
                "canonical_id": "example/static-model",
                "display_name": "Static Model",
                "publisher": "example",
                "training_policy_overrides": {"vercel": {GATEWAY: {"training_policy": {
                    "training_on_customer_data": "permitted", "source": OVERRIDE_TERMS,
                }}}},
                "routes": [_gateway_route(
                    "example/static-model",
                    display_name="Static Model (gateway)",
                    training_policy={
                        "training_on_customer_data": "conditional",
                        "source": "https://example.com/route-terms",
                        "conditions": "Synthetic route-specific terms.",
                    },
                )],
            },
            {
                "canonical_id": "example/curated-out",
                "display_name": "Curated Out",
                "publisher": "example",
                "routes": [_gateway_route("example/curated-out")],
            },
            {
                "canonical_id": "example/stale-static",
                "display_name": "Stale Static",
                "publisher": "example",
                "routes": [_gateway_route("example/stale-static")],
            },
            {
                "canonical_id": "example/registered",
                "display_name": "Registered Display",
                "publisher": "example",
                "routes": [{
                    "key": "default:openai:registered-direct",
                    "id": "openai:registered-direct",
                    "provider": "openai",
                    "model_id": "registered-direct",
                    "pricing_channel": "openai-api",
                    "execution_profiles": ["default"],
                }],
            },
        ],
        "execution_profiles": [{
            "id": "default",
            "routes": [
                "default:example/static-model",
                "default:example/curated-out",
                "default:example/stale-static",
                "default:openai:registered-direct",
            ],
        }],
        "offer_groups": [
            {
                "id": "gateway",
                "credential": "AI_GATEWAY_API_KEY",
                "routes": ["default:example/stale-static", "default:example/static-model"],
            },
            {
                "id": "openai-direct",
                "credential": "OPENAI_API_KEY",
                "routes": ["default:openai:registered-direct"],
            },
        ],
    }
    if provider_defaults:
        document["provider_defaults"] = {
            "vercel": {GATEWAY: {"training_policy": {
                "training_on_customer_data": "prohibited", "source": GATEWAY_TERMS,
            }}},
        }
    return document


@pytest.fixture
def built():
    registry = parse_model_registry(registry_document())
    catalog = load_catalog_document(catalog_document())
    return registry, catalog, catalog_gateway_routes(registry, catalog, at=AT)


def _by_key(routes):
    return {route.key: route for route in routes}


def test_curated_routes_come_first_then_every_other_priced_route_in_catalog_order(built):
    _, _, routes = built

    assert isinstance(routes, tuple)
    assert all(isinstance(route, ModelRoute) for route in routes)
    assert [route.key for route in routes] == [
        # The gateway group's order, without the route whose price ended...
        "default:example/static-model",
        # ...then every other qualifying route in catalog order.
        "default:example/static-model-latest",
        "default:example/curated-out",
        "default:example/registered",
        "default:example/new-model",
        "default:example/publisher-alias-v1",
        "default:example/dual-alias",
        "default:example/late-priced",
    ]


def test_a_catalog_model_without_a_registry_entry_gets_an_ordinary_route(built):
    registry, catalog, routes = built
    route = _by_key(routes)["default:example/new-model"]

    assert "example/new-model" not in registry.models
    assert route == ModelRoute(
        key="default:example/new-model",
        id="example/new-model",
        canonical_id="example/new-model",
        display_name="example/new-model",
        provider="vercel",
        model_id="example/new-model",
        pricing_channel=GATEWAY,
        execution_profiles=("default",),
        training_policy=None,
    )
    resolved = catalog.snapshot.resolve_price(model=route.model_id, channel=GATEWAY, at=AT)
    assert resolved.price.input_per_mtok == Decimal("0.25")


def test_a_route_for_a_registered_model_takes_its_name(built):
    _, _, routes = built
    assert _by_key(routes)["default:example/registered"].display_name == "Registered Display"


def test_a_publisher_alias_routes_to_its_canonical_model(built):
    _, _, routes = built
    route = _by_key(routes)["default:example/publisher-alias-v1"]

    assert route.canonical_id == "example/publisher-alias"
    assert route.model_id == "example/publisher-alias-v1"


def test_each_spelling_yields_one_route(built):
    _, _, routes = built

    assert len({route.key for route in routes}) == len(routes)
    assert [route.key for route in routes if route.canonical_id == "example/dual-alias"] == [
        "default:example/dual-alias"
    ]


@pytest.mark.parametrize(
    "canonical_id",
    [
        "example/unpriced",
        "example/discontinued",
        "example/future",
        "example/ended-alias",
        "example/decision",
        "example/non-wire",
        "example/stale-static",
    ],
)
def test_models_without_a_current_generative_gateway_price_and_id_get_no_route(
    built, canonical_id
):
    _, _, routes = built
    assert canonical_id not in {route.canonical_id for route in routes}


def test_static_routes_are_returned_as_they_are(built):
    registry, _, routes = built
    by_key = _by_key(routes)

    assert by_key["default:example/static-model"] is registry.route("default:example/static-model")
    # A route the gateway group leaves out is still returned.
    curated_out = registry.route("default:example/curated-out")
    assert curated_out not in registry.candidates("gateway")
    assert by_key["default:example/curated-out"] is curated_out


@pytest.mark.parametrize(
    ("key", "origin", "value", "source"),
    [
        # A registered route: its own policy, exactly as by key.
        ("default:example/static-model", "route", "conditional", "https://example.com/route-terms"),
        # A new spelling of a registered model inherits the model override.
        ("default:example/static-model-latest", "model", "permitted", OVERRIDE_TERMS),
        # An unregistered model, or one with no Gateway override: the default.
        ("default:example/new-model", "provider", "prohibited", GATEWAY_TERMS),
        ("default:example/registered", "provider", "prohibited", GATEWAY_TERMS),
    ],
)
def test_returned_routes_resolve_policy_as_registered_routes_do(built, key, origin, value, source):
    registry, _, routes = built
    effective = registry.effective_training_policy(_by_key(routes)[key])

    assert effective.origin == origin
    assert effective.policy.training_on_customer_data == value
    assert effective.policy.source == source
    assert effective.registry_version == registry.version


def test_an_unregistered_route_with_no_provider_default_is_unknown():
    registry = parse_model_registry(registry_document(provider_defaults=False))
    catalog = load_catalog_document(catalog_document())
    route = _by_key(catalog_gateway_routes(registry, catalog, at=AT))["default:example/new-model"]
    effective = registry.effective_training_policy(route)

    assert effective.origin == "unspecified"
    assert effective.policy.training_on_customer_data == "unknown"


def test_a_registered_key_and_its_route_resolve_the_same_policy(built):
    registry, _, _ = built
    for key in registry.routes:
        assert registry.effective_training_policy(key) == registry.effective_training_policy(
            registry.route(key)
        )


def test_every_returned_route_is_priced_at_at_while_the_registry_validates_at_its_version(built):
    registry, catalog, routes = built

    for route in routes:
        resolved = catalog.snapshot.resolve_price(
            model=route.model_id, channel=route.pricing_channel, at=AT
        )
        assert resolved is not None and not resolved.ended
        assert resolved.canonical_model == route.canonical_id
    # The registry is unchanged and still validates on its own version date,
    # though a returned route was first priced after it.
    assert registry == parse_model_registry(registry_document())
    validate_model_registry(registry, catalog)


def test_the_result_is_deterministic(built):
    registry, catalog, routes = built
    assert catalog_gateway_routes(registry, catalog, at=AT) == routes


def test_a_registry_without_a_gateway_group_returns_catalog_routes(built):
    document = registry_document()
    document["offer_groups"] = document["offer_groups"][1:]
    registry = parse_model_registry(document)
    _, catalog, _ = built
    routes = catalog_gateway_routes(registry, catalog, at=AT)

    assert "gateway" not in registry.offer_groups
    assert routes[0].key == "default:example/static-model"
    assert "default:example/new-model" in _by_key(routes)


def test_the_bundled_registry_and_catalog_yield_priced_gateway_ids():
    registry = load_model_registry()
    catalog = load_catalog()
    at = datetime.combine(
        date.fromisoformat(catalog.version.partition(".")[0]), time.min, tzinfo=timezone.utc
    )
    routes = catalog_gateway_routes(registry, catalog, at=at)

    assert routes
    assert len({route.key for route in routes}) == len(routes)
    for route in routes:
        assert re.fullmatch(r"[^/:\s]+/[^/:\s]+", route.id)
        assert route.provider == "vercel"
        resolved = catalog.snapshot.resolve_price(
            model=route.model_id, channel=route.pricing_channel, at=at
        )
        assert resolved is not None and resolved.canonical_model == route.canonical_id
        assert registry.effective_training_policy(route).registry_version == registry.version
    # Catalog models the registry does not list are reachable too.
    assert any(route.key not in registry.routes for route in routes)
    assert registry == load_model_registry()


def test_the_function_is_exported():
    assert "catalog_gateway_routes" in metergraph_core.__all__


@pytest.mark.parametrize("name, expected", [
    ("example/text-batch", True),
    (" Text-BATCH ", True),
    ("example/batch-encoder", False),
    ("example/text-batch-preview", False),
    ("example/text", False),
])
def test_batch_variant_id(name, expected):
    assert is_batch_model(name) is expected


def test_batch_filter_checks_canonical_and_alias_ids_without_changing_prices():
    registry = parse_model_registry(registry_document())
    document = catalog_document()
    document["models"].extend([
        _model("example/offline-batch", [_alias("example/offline")], [_price()]),
        _model("example/text", [_alias("example/text"), _alias("example/text-batch")], [_price()]),
    ])
    catalog = load_catalog_document(document)
    all_routes = catalog_gateway_routes(registry, catalog, at=AT)
    assert all_routes == catalog_gateway_routes(registry, catalog, at=AT, include_batch=True)
    excluded = {"example/offline", "example/text-batch"}
    assert excluded | {"example/text"} <= {r.model_id for r in all_routes}
    assert catalog_gateway_routes(registry, catalog, at=AT, include_batch=False) == tuple(
        route for route in all_routes if route.model_id not in excluded
    )
    for model_id in excluded:
        assert catalog.snapshot.resolve_price(model=model_id, channel=GATEWAY, at=AT) is not None
    assert "is_batch_model" in metergraph_core.__all__
