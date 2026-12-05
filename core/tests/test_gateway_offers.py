import copy
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

import metergraph_core
from metergraph_core import (
    GATEWAY_EXCLUSION_REASONS,
    load_catalog_document,
    parse_model_registry,
    project_gateway_offers,
    validate_model_registry,
)

AT = datetime(2026, 12, 1, tzinfo=timezone.utc)
GATEWAY = "vercel-ai-gateway"
GATEWAY_TERMS = "https://example.com/gateway-terms"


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


def _model(canonical_id, aliases, prices, **fields):
    return {
        "canonical_id": canonical_id,
        "publisher": canonical_id.split("/", 1)[0],
        "aliases": aliases,
        "prices": prices,
        **fields,
    }


def _gateway_alias(alias, provider="vercel", **fields):
    return {"provider": provider, "alias": alias, "channel": GATEWAY, **fields}


def catalog_document():
    return {
        "version": "2026-11-01",
        "currency": "USD",
        "pricing_verified_at": "2026-11-01",
        "models": [
            _model("example/static-model", [_gateway_alias("example/static-model")], [_price()]),
            _model("example/withdrawn", [_gateway_alias("example/withdrawn")], [_price()]),
            _model("example/missing", [_gateway_alias("example/missing")], [_price()]),
            _model(
                "example/registered",
                [
                    {"provider": "openai", "alias": "registered-direct", "channel": "openai-api"},
                    _gateway_alias("example/registered"),
                ],
                [_price("openai-api"), _price(input_per_mtok=1.5)],
            ),
            _model(
                "example/new-model",
                [_gateway_alias("example/new-model")],
                [_price(input_per_mtok=0.25, rules={"varies_by_provider": True})],
            ),
            # Only the publisher's alias names it on the Gateway channel.
            _model(
                "example/publisher-alias",
                [_gateway_alias("example/publisher-alias-v1", provider="example")],
                [_price(input_per_mtok=0.5)],
            ),
            _model(
                "example/unpriced",
                [
                    {"provider": "openai", "alias": "unpriced-direct", "channel": "openai-api"},
                    _gateway_alias("example/unpriced"),
                ],
                [_price("openai-api")],
            ),
            _model(
                "example/discontinued",
                [_gateway_alias("example/discontinued")],
                [_price(effective_to="2026-11-15")],
            ),
            _model(
                "example/decision",
                [_gateway_alias("example/decision")],
                [_price()],
                model_class="decision",
            ),
            _model("example/dup", [_gateway_alias("example/dup")], [_price()]),
        ],
    }


def registry_document():
    def gateway_route(model_id):
        return {
            "key": f"default:{model_id}",
            "id": model_id,
            "provider": "vercel",
            "model_id": model_id,
            "pricing_channel": GATEWAY,
            "execution_profiles": ["default"],
        }

    return {
        "version": "2026-11-01",
        "provider_defaults": {
            "vercel": {GATEWAY: {"training_policy": {
                "training_on_customer_data": "prohibited", "source": GATEWAY_TERMS,
            }}},
            "openai": {"openai-api": {"training_policy": {
                "training_on_customer_data": "permitted",
                "source": "https://example.com/direct-terms",
            }}},
        },
        "models": [
            {
                "canonical_id": "example/static-model",
                "display_name": "Static Model",
                "publisher": "example",
                "routes": [gateway_route("example/static-model")],
            },
            {
                "canonical_id": "example/withdrawn",
                "display_name": "Withdrawn",
                "publisher": "example",
                "routes": [gateway_route("example/withdrawn")],
            },
            {
                "canonical_id": "example/missing",
                "display_name": "Missing",
                "publisher": "example",
                "routes": [gateway_route("example/missing")],
            },
            {
                "canonical_id": "example/registered",
                "display_name": "Registered Display",
                "publisher": "example",
                "released": "2026-01-02",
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
                "default:example/withdrawn",
                "default:example/missing",
                "default:openai:registered-direct",
            ],
        }],
        "offer_groups": [
            {
                "id": "gateway",
                "credential": "AI_GATEWAY_API_KEY",
                "routes": ["default:example/static-model", "default:example/missing"],
            },
            {
                "id": "openai-direct",
                "credential": "OPENAI_API_KEY",
                "routes": ["default:openai:registered-direct"],
            },
        ],
    }


def gateway_models():
    def language(model_id, **fields):
        return {"id": model_id, "object": "model", "type": "language", **fields}

    return {
        "object": "list",
        "data": [
            language("example/static-model", name="Gateway Static Name"),
            language("example/withdrawn"),
            language("example/registered", name="Gateway Registered Name"),
            language(
                "example/new-model", name="New Model", owned_by="example",
                released=1786665600,
                modalities={"input": ["text", "image"], "output": ["text"]},
            ),
            # An older entry with no modalities: its type alone decides.
            language("example/publisher-alias-v1", name="Publisher Alias"),
            language(
                "example/image-output",
                modalities={"input": ["text"], "output": ["image"]},
            ),
            language("example/unreadable-modalities", modalities={"output": "text"}),
            language("example/unpriced"),
            language("example/discontinued"),
            language("example/decision"),
            language("example/dup"),
            language("example/dup"),
            {"id": "example/image", "type": "image"},
            language("example/unknown"),
            {"type": "language"},
        ],
    }


@pytest.fixture
def inputs():
    return registry_document(), catalog_document(), gateway_models()


def _project(inputs):
    registry_doc, catalog_doc, gateway = inputs
    registry = parse_model_registry(registry_doc)
    catalog = load_catalog_document(catalog_doc)
    return registry, catalog, project_gateway_offers(registry, catalog, gateway, at=AT)


def _offers(projection):
    return {offer.gateway_id: offer for offer in projection.offers}


def test_a_catalog_model_without_a_registry_entry_becomes_a_gateway_candidate(inputs):
    registry, _, projection = _project(inputs)
    offer = _offers(projection)["example/new-model"]

    assert "example/new-model" not in registry.models
    assert offer.origin == "projected"
    route = projection.registry.route("default:example/new-model")
    assert offer.route is route
    assert (route.id, route.provider, route.model_id, route.pricing_channel) == (
        "example/new-model", "vercel", "example/new-model", GATEWAY,
    )
    assert route in projection.registry.candidates("gateway")
    assert route in projection.registry.reachable_candidates({"AI_GATEWAY_API_KEY"})
    assert route in projection.registry.routes_for_execution_profile("default")
    model = projection.registry.model("example/new-model")
    assert (model.display_name, model.publisher, model.released) == (
        "New Model", "example", date(2026, 8, 14),
    )
    assert (offer.gateway_name, offer.gateway_owned_by, offer.gateway_released) == (
        "New Model", "example", date(2026, 8, 14),
    )
    # The catalog's dated row and rules price it; the Gateway list never does.
    assert offer.price.canonical_model == "example/new-model"
    assert offer.price.price.input_per_mtok == Decimal("0.25")
    assert offer.price.price.source_url == "https://example.com/pricing"
    assert offer.price.rules["varies_by_provider"] is True


def test_every_entry_not_offered_has_a_distinguishing_reason(inputs):
    _, _, projection = _project(inputs)
    reasons = {
        (item.gateway_id, item.reason) for item in projection.exclusions
    }

    assert reasons == {
        ("example/image-output", "not_text_output"),
        ("example/unreadable-modalities", "invalid_entry"),
        ("example/unpriced", "no_effective_price"),
        ("example/discontinued", "no_effective_price"),
        ("example/decision", "not_generative"),
        ("example/dup", "ambiguous_identity"),
        ("example/image", "not_language"),
        ("example/unknown", "not_in_catalog"),
        (None, "invalid_entry"),
        ("example/missing", "not_in_gateway"),
    }
    assert {item.reason for item in projection.exclusions} <= set(GATEWAY_EXCLUSION_REASONS)
    assert set(_offers(projection)) == {
        "example/static-model",
        "example/withdrawn",
        "example/registered",
        "example/new-model",
        "example/publisher-alias-v1",
    }


def test_a_publisher_alias_on_the_gateway_channel_resolves_to_its_canonical_model(inputs):
    _, _, projection = _project(inputs)
    offer = _offers(projection)["example/publisher-alias-v1"]

    assert offer.canonical_id == "example/publisher-alias"
    assert offer.route.key == "default:example/publisher-alias-v1"
    assert offer.route.canonical_id == "example/publisher-alias"
    assert offer.route.display_name == "Publisher Alias"


def test_a_static_route_wins_over_the_gateway_list(inputs):
    registry, _, projection = _project(inputs)
    offer = _offers(projection)["example/static-model"]

    assert offer.origin == "static"
    assert offer.route is registry.route("default:example/static-model")
    assert offer.route.display_name == "Static Model"


def test_a_static_route_outside_the_base_offer_group_is_still_offered(inputs):
    # Base offer-group membership is curation, not a deny list.
    registry, _, projection = _project(inputs)
    offer = _offers(projection)["example/withdrawn"]
    route = registry.route("default:example/withdrawn")

    assert offer.origin == "static"
    assert offer.route is route
    assert route not in registry.candidates("gateway")
    assert route in projection.registry.candidates("gateway")
    base = registry.candidates("gateway")
    assert projection.registry.candidates("gateway") == base + tuple(
        offer.route for offer in projection.offers if offer.route not in base
    )
    # It was already executable, so the profile gains only projected routes.
    assert projection.registry.routes_for_execution_profile("default") == (
        registry.routes_for_execution_profile("default")
        + tuple(
            offer.route for offer in projection.offers if offer.origin == "projected"
        )
    )


@pytest.mark.parametrize(
    ("modalities", "offered"),
    [
        ({"input": ["text"], "output": ["text"]}, True),
        ({"input": ["text"], "output": ["Text", "image"]}, True),
        ({"input": ["text"]}, True),
        (None, True),
        ({"output": ["image"]}, False),
        ({"output": []}, False),
    ],
)
def test_declared_output_modalities_must_include_text(inputs, modalities, offered):
    registry_doc, catalog_doc, _ = inputs
    entry = {"id": "example/new-model", "type": "language"}
    if modalities is not None:
        entry["modalities"] = modalities
    _, _, projection = _project((registry_doc, catalog_doc, [entry]))

    assert ("example/new-model" in _offers(projection)) is offered
    if not offered:
        assert ("example/new-model", "not_text_output") in {
            (item.gateway_id, item.reason) for item in projection.exclusions
        }


@pytest.mark.parametrize(
    "modalities",
    [
        {"output": {"text": False}},
        {"output": {"text": True}},
        {"output": "text"},
        {"output": ("text",)},
        {"output": ["text", 1]},
        "text",
        ["text"],
    ],
    ids=["mapping-false", "mapping-true", "string", "tuple", "non-string", "bare-string", "bare-list"],
)
def test_an_unreadable_output_declaration_is_not_offered(inputs, modalities):
    registry_doc, catalog_doc, _ = inputs
    entry = {"id": "example/new-model", "type": "language", "modalities": modalities}
    _, _, projection = _project((registry_doc, catalog_doc, [entry]))

    assert projection.offers == ()
    assert ("example/new-model", "invalid_entry") in {
        (item.gateway_id, item.reason) for item in projection.exclusions
    }


def test_a_projected_route_reuses_the_registered_model_and_keeps_its_direct_route(inputs):
    registry, _, projection = _project(inputs)
    offer = _offers(projection)["example/registered"]
    model = projection.registry.model("example/registered")

    assert offer.origin == "projected"
    assert offer.route.display_name == "Registered Display"
    assert model.released == date(2026, 1, 2)
    assert [route.key for route in model.routes] == [
        "default:openai:registered-direct",
        "default:example/registered",
    ]
    assert projection.registry.candidates("openai-direct") == registry.candidates(
        "openai-direct"
    )


def test_projected_routes_inherit_the_serving_providers_training_policy(inputs):
    _, _, projection = _project(inputs)
    registry = projection.registry

    for key in ("default:example/new-model", "default:example/registered"):
        effective = registry.effective_training_policy(key)
        assert effective.origin == "provider"
        assert effective.policy.training_on_customer_data == "prohibited"
        assert effective.policy.source == GATEWAY_TERMS
    direct = registry.effective_training_policy("default:openai:registered-direct")
    assert direct.policy.training_on_customer_data == "permitted"


def test_inputs_are_unchanged_and_the_base_registry_is_a_prefix(inputs):
    before = copy.deepcopy(inputs)
    registry, catalog, projection = _project(inputs)

    assert inputs == before
    assert registry == parse_model_registry(before[0])
    for group in registry.offer_groups:
        base = registry.candidates(group)
        assert projection.registry.candidates(group)[: len(base)] == base
    for profile in registry.execution_profiles:
        base = registry.routes_for_execution_profile(profile)
        assert projection.registry.routes_for_execution_profile(profile)[: len(base)] == base
    assert set(registry.routes) < set(projection.registry.routes)
    assert projection.base_registry_version == registry.version
    assert (projection.catalog_version, projection.catalog_content_hash) == (
        catalog.version, catalog.content_hash,
    )
    assert projection.at == AT


def test_the_projected_registry_validates_against_its_catalog(inputs):
    _, catalog, projection = _project(inputs)
    validate_model_registry(projection.registry, catalog)


def test_an_empty_gateway_list_offers_nothing_and_keeps_the_base(inputs):
    registry, catalog, _ = _project(inputs)
    projection = project_gateway_offers(registry, catalog, [], at=AT)

    assert projection.offers == ()
    assert projection.registry == registry
    assert {item.reason for item in projection.exclusions} == {"not_in_gateway"}


def test_a_projected_route_key_already_in_use_is_ambiguous(inputs):
    registry_doc, catalog_doc, gateway = inputs
    registry_doc["models"][3]["routes"][0]["key"] = "default:example/registered"
    registry_doc["execution_profiles"][0]["routes"][3] = "default:example/registered"
    registry_doc["offer_groups"][1]["routes"] = ["default:example/registered"]
    _, _, projection = _project((registry_doc, catalog_doc, gateway))

    assert "example/registered" not in _offers(projection)
    assert ("example/registered", "ambiguous_identity") in {
        (item.gateway_id, item.reason) for item in projection.exclusions
    }


@pytest.mark.parametrize("value", ["not a list", None, 3])
def test_a_gateway_list_that_is_not_a_list_is_rejected(inputs, value):
    registry, catalog, _ = _project(inputs)
    with pytest.raises(TypeError):
        project_gateway_offers(registry, catalog, value, at=AT)


def test_the_projection_api_is_exported():
    for name in (
        "GATEWAY_EXCLUSION_REASONS", "GatewayExclusion", "GatewayOffer",
        "GatewayProjection", "project_gateway_offers",
    ):
        assert name in metergraph_core.__all__
