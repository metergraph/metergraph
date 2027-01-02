from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
from types import MappingProxyType

import pytest

from metergraph_core import load_catalog
from metergraph_core.models import (
    ModelRegistryError,
    ReleaseDate,
    load_model_registry,
    parse_model_registry,
    validate_model_registry,
)


def document():
    return {
        "version": "2026-09-25",
        "models": [
            {
                "canonical_id": "openai/gpt-5.6-sol",
                "display_name": "GPT-5.6 Sol",
                "publisher": "openai",
                "routes": [
                    {
                        "key": "gateway:openai/gpt-5.6-sol",
                        "id": "openai/gpt-5.6-sol",
                        "provider": "vercel",
                        "model_id": "openai/gpt-5.6-sol",
                        "pricing_channel": "vercel-ai-gateway",
                        "execution_profiles": ["default"],
                    },
                    {
                        "key": "openai-direct:openai:gpt-5.6",
                        "id": "openai:gpt-5.6",
                        "provider": "openai",
                        "model_id": "gpt-5.6",
                        "display_name": "GPT-5.6 Sol (direct)",
                        "pricing_channel": "openai-api",
                        "execution_profiles": ["default"],
                    },
                ],
            }
        ],
        "execution_profiles": [
            {
                "id": "default",
                "routes": [
                    "gateway:openai/gpt-5.6-sol",
                    "openai-direct:openai:gpt-5.6",
                ],
            }
        ],
        "offer_groups": [
            {
                "id": "gateway",
                "credential": "AI_GATEWAY_API_KEY",
                "routes": ["gateway:openai/gpt-5.6-sol"],
            },
            {
                "id": "openai-direct",
                "credential": "OPENAI_API_KEY",
                "routes": ["openai-direct:openai:gpt-5.6"],
            },
        ],
    }


def test_registry_version_accepts_a_same_day_revision():
    value = document()
    value["version"] = "2026-09-25.2"
    assert parse_model_registry(value).version == "2026-09-25.2"


def test_mai_thinking_is_only_in_direct_foundry_offer():
    registry = load_model_registry()
    routes = registry.candidates("azure-foundry-direct")
    assert [route.id for route in routes] == ["azure_foundry:MAI-Thinking-1"]
    assert routes[0].model_id == "MAI-Thinking-1"
    assert routes[0].pricing_channel == "azure-foundry-global-standard"
    assert "azure_foundry:MAI-Thinking-1" not in [route.id for route in registry.candidates("gateway")]


@pytest.mark.parametrize(
    "version",
    ["2026-09-25.0", "2026-09-25.01", "2026-09-25.next", "2026-09-25.1.1"],
)
def test_registry_version_rejects_invalid_same_day_revisions(version):
    value = document()
    value["version"] = version
    with pytest.raises(ModelRegistryError, match="ISO date"):
        parse_model_registry(value)


def test_parse_model_registry_keeps_routes_immutable_and_distinct():
    registry = parse_model_registry(document())
    gateway, direct = registry.routes_for_execution_profile("default")
    assert gateway.canonical_id == direct.canonical_id == "openai/gpt-5.6-sol"
    assert gateway.display_name == "GPT-5.6 Sol"
    assert direct.display_name == "GPT-5.6 Sol (direct)"
    assert registry.model("openai/gpt-5.6-sol").publisher == "openai"
    assert isinstance(registry.models, MappingProxyType)
    with pytest.raises(TypeError):
        registry.routes["another:model"] = gateway


def test_offer_groups_and_credentials_preserve_declared_order():
    registry = parse_model_registry(document())
    assert [route.id for route in registry.candidates("gateway")] == [
        "openai/gpt-5.6-sol"
    ]
    assert [
        route.id
        for route in registry.reachable_candidates(
            {"OPENAI_API_KEY", "AI_GATEWAY_API_KEY"}
        )
    ] == ["openai/gpt-5.6-sol", "openai:gpt-5.6"]


def test_execution_profiles_preserve_declared_route_order():
    value = document()
    value["execution_profiles"][0]["routes"].reverse()
    registry = parse_model_registry(value)
    assert [route.id for route in registry.routes_for_execution_profile("default")] == [
        "openai:gpt-5.6",
        "openai/gpt-5.6-sol",
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_model", "duplicate canonical model"),
        ("duplicate_route", "duplicate route id"),
        ("duplicate_candidate", "duplicate candidate id"),
        ("duplicate_physical_route", "duplicate physical route"),
        ("duplicate_offer_group", "duplicate offer group"),
        ("unknown_offer_group", "unknown offer group"),
        ("unknown_offer_route", "unknown route"),
        ("incompatible_offer_route", "not available to execution profile"),
        ("incompatible_offer_provider", "requires provider"),
        ("unexpected_credential", "requires credential"),
        ("unknown_execution_profile", "unknown execution profile"),
        ("unknown_provider", "unknown route provider"),
        ("incompatible_provider_channel", "cannot use pricing channel"),
        ("publisher_mismatch", "publisher"),
        ("blank_route_field", "needs provider"),
    ],
)
def test_invalid_registry_references_fail_closed(mutation, message):
    value = document()
    if mutation == "duplicate_model":
        value["models"].append({**value["models"][0]})
    elif mutation == "duplicate_route":
        value["models"].append(
                {
                    **value["models"][0],
                    "canonical_id": "other/model",
                    "publisher": "other",
                    "routes": [{**value["models"][0]["routes"][0]}],
            }
        )
    elif mutation == "duplicate_candidate":
        value["models"][0]["routes"].append(
            {
                **value["models"][0]["routes"][0],
                "key": "gateway:duplicate-key",
            }
        )
    elif mutation == "duplicate_physical_route":
        value["models"][0]["routes"].append(
            {
                **value["models"][0]["routes"][0],
                "key": "gateway:duplicate-key",
                "id": "openai/duplicate-id",
            }
        )
    elif mutation == "duplicate_offer_group":
        value["offer_groups"].append({**value["offer_groups"][0]})
    elif mutation == "unknown_offer_group":
        value["offer_groups"][0]["id"] = "another"
    elif mutation == "unknown_offer_route":
        value["offer_groups"][0]["routes"] = ["missing:route"]
    elif mutation == "incompatible_offer_route":
        value["models"][0]["routes"][0]["execution_profiles"] = ["bedrock"]
    elif mutation == "incompatible_offer_provider":
        value["offer_groups"][0]["routes"] = [
            "openai-direct:openai:gpt-5.6"
        ]
    elif mutation == "unexpected_credential":
        value["offer_groups"][0]["credential"] = "AI_GATEWAY_APY_KEY"
    elif mutation == "unknown_execution_profile":
        value["models"][0]["routes"][0]["execution_profiles"] = ["another"]
    elif mutation == "unknown_provider":
        value["models"][0]["routes"][0]["provider"] = "vercle"
    elif mutation == "incompatible_provider_channel":
        value["offer_groups"].pop()
        value["models"][0]["routes"][1]["provider"] = "anthropic"
    elif mutation == "publisher_mismatch":
        value["models"][0]["publisher"] = "opena1"
    else:
        value["models"][0]["routes"][0]["provider"] = "   "
    with pytest.raises(ModelRegistryError, match=message):
        parse_model_registry(value)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_version",
        "models_not_list",
        "routes_not_list",
        "execution_profiles_not_list",
        "offer_groups_not_list",
    ],
)
def test_registry_document_shape_is_required(mutation):
    value = document()
    if mutation == "missing_version":
        value.pop("version")
    elif mutation == "models_not_list":
        value["models"] = {}
    elif mutation == "routes_not_list":
        value["models"][0]["routes"] = {}
    elif mutation == "execution_profiles_not_list":
        value["execution_profiles"] = {}
    else:
        value["offer_groups"] = {}
    with pytest.raises(ModelRegistryError):
        parse_model_registry(value)


def test_bundled_registry_preserves_current_execution_and_product_fields():
    registry = load_model_registry()
    assert registry.version == "2027-01-02"
    existing_gateway_ids = [
        "anthropic/claude-sonnet-5",
        "anthropic/claude-opus-5",
        "anthropic/claude-opus-4.8",
        "anthropic/claude-haiku-4.5",
        "openai/gpt-5.6-sol",
        "openai/gpt-5.6-luna",
        "openai/gpt-5.6-terra",
        "openai/gpt-6-luna",
        "openai/gpt-6-sol",
        "openai/gpt-6-astra",
        "openai/gpt-5.4-mini",
        "openai/gpt-5.4-nano",
        "openai/gpt-5-mini",
        "google/gemini-3.6-flash",
        "google/gemini-3.1-pro-preview",
        "moonshotai/kimi-k3",
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-flash",
        "minimax/minimax-m3",
        "anthropic/claude-fable-5",
        "anthropic/claude-fable-5.1",
        "google/gemini-3.8-flash",
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.1-flash-lite",
        "google/gemma-4-31b-it",
        "google/gemma-4-26b-a4b-it",
        "moonshotai/kimi-k2.5",
        "xai/grok-4.1-fast-reasoning",
        "xai/grok-4.1-fast-non-reasoning",
        "mistral/ministral-14b",
        "nvidia/nemotron-3-super-120b-a12b",
        "zai/glm-5.3-flash",
        "deepseek/deepseek-v4.1-flash",
        "alibaba/qwen3.8-flash",
        "inception/mercury-2.5",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "openai/gpt-6.1-sol",
        "xai/grok-4.7",
        "moonshotai/kimi-k2.7-code",
        "zai/glm-5.3",
        "anthropic/claude-sonnet-4.6",
        "xai/grok-4.3",
        "anthropic/claude-haiku-5.5",
        "google/gemini-4-argon",
        "mistral/mistral-large-4",
        "meta/muse-wonder-1.0",
        "meta/muse-spark-open",
        "nvidia/nemotron-3.5-super-vl",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash-1017-fast",
        "inception/mercury-3",
        "minimax/minimax-m3.1-flash",
    ]
    assert [route.id for route in registry.candidates("gateway")][:len(existing_gateway_ids)] == existing_gateway_ids
    gateway_ids = {route.id for route in registry.candidates("gateway")}
    assert {
        "anthropic/claude-opus-5.6",
        "anthropic/claude-sonnet-5.6",
        "google/gemini-helium",
        "moonshotai/kimi-k3.2-flash",
    } <= gateway_ids
    assert "liquid/lfm2.5-24b-a2b" not in gateway_ids
    assert "reflection/beam" not in gateway_ids
    assert "reflection/beam-free" not in gateway_ids
    assert "nvidia/nemotron-3.5-lightning-free" not in gateway_ids
    assert "elorian/glimpse" not in gateway_ids
    assert [route.id for route in registry.candidates("fireworks")] == [
        "fireworks:accounts/fireworks/models/glm-5p2",
        "fireworks:accounts/fireworks/models/qwen3p7-plus",
    ]
    assert [route.id for route in registry.candidates("openai-direct")] == [
        "openai:gpt-5.6",
        "openai:gpt-5.6-terra",
        "openai:gpt-5.6-luna",
        "openai:gpt-5.4",
        "openai:gpt-5.4-mini",
        "openai:gpt-5.4-nano",
        "openai:gpt-6.1-sol",
        "openai:gpt-6.1-terra",
        "openai:gpt-6.2-sol",
        "openai:gpt-6.2-astra",
    ]
    assert [route.id for route in registry.candidates("moonshot-direct")] == [
        "moonshotai:kimi-k3.1-pro",
        "moonshotai:kimi-k3.1-pro-highspeed",
    ]
    assert [route.id for route in registry.candidates("anthropic-direct")] == [
        "anthropic:claude-opus-5",
        "anthropic:claude-opus-4-8",
        "anthropic:claude-sonnet-5",
        "anthropic:claude-haiku-4-5",
        "anthropic:claude-sonnet-5-5",
        "anthropic:claude-haiku-5-5",
    ]
    assert [route.id for route in registry.candidates("bedrock")] == [
        "anthropic/claude-sonnet-5",
        "openai/gpt-5.6-sol",
        "openai/gpt-5.6-luna",
        "openai/gpt-5.6-terra",
        "google/gemma-3-27b-it",
        "moonshotai/kimi-k2.5",
        "deepseek/deepseek-v3.2",
        "deepseek/deepseek-v3.1",
    ]
    assert len(registry.routes_for_execution_profile("default")) == 102
    deepinfra = registry.candidates("deepinfra-direct")
    assert [(route.model_id, route.pricing_channel) for route in deepinfra] == [
        ("Qwen/Qwen3.5-4B", "deepinfra-api")
    ]
    assert len(registry.routes_for_execution_profile("bedrock")) == 8


def test_candidate_ids_may_repeat_across_execution_profiles():
    value = document()
    value["models"][0]["routes"].append(
        {
            "key": "bedrock:openai/gpt-5.6-sol",
            "id": "openai/gpt-5.6-sol",
            "provider": "bedrock",
            "model_id": "us.openai.gpt-5.6-sol",
            "pricing_channel": "aws-bedrock",
            "execution_profiles": ["bedrock"],
        }
    )
    value["offer_groups"].append(
        {
            "id": "bedrock",
            "credential": None,
            "routes": ["bedrock:openai/gpt-5.6-sol"],
        }
    )
    value["execution_profiles"].append(
        {
            "id": "bedrock",
            "routes": ["bedrock:openai/gpt-5.6-sol"],
        }
    )
    registry = parse_model_registry(value)
    assert registry.candidates("gateway")[0].id == "openai/gpt-5.6-sol"
    assert registry.candidates("bedrock")[0].id == "openai/gpt-5.6-sol"
    assert registry.candidates("bedrock")[0].provider == "bedrock"


def test_released_is_optional_and_must_be_a_calendar_date():
    value = document()
    assert parse_model_registry(value).model("openai/gpt-5.6-sol").released is None
    value["models"][0]["released"] = "2026-08-26"
    assert parse_model_registry(value).model("openai/gpt-5.6-sol").released == date(2026, 8, 26)
    value["models"][0]["released"] = "August 2026"
    with pytest.raises(ModelRegistryError, match="released must be an ISO date"):
        parse_model_registry(value)


def test_release_date_prefers_the_recorded_date_and_names_its_basis():
    value = document()
    value["models"][0]["released"] = "2026-08-26"
    registry = parse_model_registry(value)
    assert registry.release_date("openai/gpt-5.6-sol", load_catalog()) == ReleaseDate(
        date(2026, 8, 26), "released"
    )


def test_release_date_falls_back_to_the_earliest_price_window():
    """Without a recorded date the catalog's first price stands in, and says
    so, so a reader can tell a launch date from a pricing date."""
    registry = parse_model_registry(document())
    catalog = load_catalog()
    entry = next(
        entry for entry in catalog.document["models"]
        if entry["canonical_id"] == "openai/gpt-5.6-sol"
    )
    earliest = min(date.fromisoformat(str(price["effective_from"])) for price in entry["prices"])

    assert registry.release_date("openai/gpt-5.6-sol", catalog) == ReleaseDate(earliest, "first_price")
    assert registry.release_date("example/not-a-model", catalog) is None


def test_release_date_fallback_reads_timestamp_price_windows():
    """A price window may start at a timestamp, which the catalog accepts;
    the earliest window still wins, whichever form it was written in."""
    registry = parse_model_registry(document())
    catalog = load_catalog()
    entry = next(
        entry for entry in catalog.document["models"]
        if entry["canonical_id"] == "openai/gpt-5.6-sol"
    )
    entry["prices"] = [
        {"effective_from": "2026-09-10T04:00:00+00:00"},
        {"effective_from": "2026-04-24"},
        {"effective_from": "2026-07-01T00:00:00"},
    ]
    assert registry.release_date("openai/gpt-5.6-sol", catalog) == ReleaseDate(
        date(2026, 4, 24), "first_price"
    )


def test_every_bundled_model_has_a_release_date():
    registry = load_model_registry()
    catalog = load_catalog()
    version_day = date.fromisoformat(registry.version.split(".", 1)[0])
    for canonical_id, model in registry.models.items():
        release = registry.release_date(canonical_id, catalog)
        assert release is not None, canonical_id
        assert release.date <= version_day, canonical_id
        assert release.basis == (
            "released" if model.released is not None else "first_price"
        ), canonical_id



def test_bundled_registry_routes_resolve_in_pricing_catalog():
    validate_model_registry(load_model_registry(), load_catalog())


def test_glm_5_3_flash_is_a_priced_gateway_candidate():
    registry = load_model_registry()
    route = registry.route("default:zai/glm-5.3-flash")
    assert route in registry.candidates("gateway")
    assert route in registry.reachable_candidates({"AI_GATEWAY_API_KEY"})
    assert (route.canonical_id, route.display_name) == (
        "zai/glm-5.3-flash",
        "GLM 5.3 Flash",
    )
    assert (route.provider, route.model_id, route.pricing_channel) == (
        "vercel",
        "zai/glm-5.3-flash",
        "vercel-ai-gateway",
    )

    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 9, 26, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == "zai/glm-5.3-flash"
    assert resolved.price.input_per_mtok == Decimal("0.15")
    assert resolved.price.output_per_mtok == Decimal("0.50")


@pytest.mark.parametrize(
    ("model", "display_name", "input_rate", "output_rate"),
    [
        ("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "0.30", "1.20"),
        ("alibaba/qwen3.8-flash", "Qwen 3.8 Flash", "0.15", "0.47"),
        ("inception/mercury-2.5", "Mercury 2.5", "0.04", "0.15"),
    ],
)
def test_low_cost_gateway_models_are_priced_candidates(
    model, display_name, input_rate, output_rate,
):
    registry = load_model_registry()
    route = registry.route(f"default:{model}")
    assert route in registry.candidates("gateway")
    assert route in registry.reachable_candidates({"AI_GATEWAY_API_KEY"})
    assert (route.canonical_id, route.display_name) == (model, display_name)
    assert (route.provider, route.model_id, route.pricing_channel) == (
        "vercel",
        model,
        "vercel-ai-gateway",
    )

    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 9, 29, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == model
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)


def test_a_retired_model_is_priced_but_never_offered_or_routed():
    # Anthropic retired Claude 3 Haiku on 2026-04-20: a request to it fails, so
    # it cannot be a candidate. Its price stays, for the traffic captured
    # while it was served.
    registry = load_model_registry()
    offered = {
        route.id
        for group in registry.offer_groups
        for route in registry.candidates(group)
    }
    assert "anthropic/claude-3-haiku" not in offered
    for profile in ("default", "bedrock"):
        assert "anthropic/claude-3-haiku" not in {
            route.canonical_id for route in registry.routes_for_execution_profile(profile)
        }
    assert "default:anthropic/claude-3-haiku" not in registry.routes

    resolved = load_catalog().snapshot.resolve_price(
        model="claude-3-haiku",
        channel="anthropic-api",
        at=datetime(2026, 3, 1, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == "anthropic/claude-3-haiku"


@pytest.mark.parametrize(
    "model",
    ["google/gemini-3.5-flash", "google/gemini-3.7-flash"],
)
def test_deprecated_gemini_flash_models_are_not_offered_but_keep_history(model):
    registry = load_model_registry()
    route = registry.route(f"default:{model}")

    assert route not in registry.candidates("gateway")
    assert route in registry.routes_for_execution_profile("default")
    assert load_catalog().snapshot.resolve_price(
        model=model,
        channel="vercel-ai-gateway",
        at=datetime(2026, 10, 7, tzinfo=timezone.utc),
    ) is not None


@pytest.mark.parametrize(
    ("model", "display_name", "input_rate", "output_rate"),
    [
        ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5", "0.10", "0.50"),
        ("google/gemini-4-argon", "Gemini 4 Argon", "2.00", "10.00"),
        ("mistral/mistral-large-4", "Mistral Large 4", "0.68", "2.09"),
        ("meta/muse-wonder-1.0", "Muse Wonder 1.0", "4.00", "20.00"),
    ],
)
def test_october_gateway_candidates_are_priced(
    model, display_name, input_rate, output_rate
):
    registry = load_model_registry()
    route = registry.route(f"default:{model}")

    assert route in registry.candidates("gateway")
    assert (route.canonical_id, route.display_name) == (model, display_name)
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 10, 13, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)


@pytest.mark.parametrize(
    ("route_key", "canonical_id", "display_name", "input_rate", "output_rate"),
    [
        (
            "default:deepseek/deepseek-v4.1-flash-1017",
            "deepseek/deepseek-v4.1-flash-1017",
            "DeepSeek V4.1 Flash 1017",
            "0.15",
            "0.60",
        ),
        (
            "default:deepseek/deepseek-v4.1-flash-1017-fast",
            "deepseek/deepseek-v4.1-flash-1017-fast",
            "DeepSeek V4.1 Flash 1017 Fast",
            "0.60",
            "2.40",
        ),
        (
            "default:inception/mercury-3",
            "inception/mercury-3",
            "Mercury 3",
            "0.10",
            "0.35",
        ),
    ],
)
def test_october_19_gateway_routes_are_priced_candidates(
    route_key, canonical_id, display_name, input_rate, output_rate
):
    registry = load_model_registry()
    route = registry.route(route_key)

    assert route in registry.candidates("gateway")
    assert route in registry.reachable_candidates({"AI_GATEWAY_API_KEY"})
    assert (route.canonical_id, route.display_name) == (canonical_id, display_name)
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 10, 19, 5, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)


def test_minimax_m3_1_flash_is_a_gateway_candidate_after_its_promotion():
    registry = load_model_registry()
    route = registry.route("default:minimax/minimax-m3.1-flash")

    assert route in registry.reachable_candidates({"AI_GATEWAY_API_KEY"})
    assert (route.provider, route.model_id, route.pricing_channel) == (
        "vercel",
        "minimax/minimax-m3.1-flash",
        "vercel-ai-gateway",
    )
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 10, 27, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == "minimax/minimax-m3.1-flash"
    assert resolved.price.input_per_mtok == Decimal("0.15")
    assert resolved.price.output_per_mtok == Decimal("0.60")


@pytest.mark.parametrize(
    ("offer_group", "route_key", "canonical_id", "display_name", "model_id",
     "input_rate", "output_rate", "cache_read_rate"),
    [
        ("gateway", "default:google/gemini-4-carbon", "google/gemini-4-carbon",
         "Gemini 4 Carbon", "google/gemini-4-carbon", "2.00", "10.00", "0.10"),
        ("gateway", "default:google/gemini-4-hydrogen", "google/gemini-4-hydrogen",
         "Gemini 4 Hydrogen", "google/gemini-4-hydrogen", "1.50", "7.50", "0.075"),
        ("gateway", "default:alibaba/qwen4-max", "alibaba/qwen4-max",
         "Qwen 4 Max", "alibaba/qwen4-max", "1.50", "4.50", "0.075"),
        ("gateway", "default:openai/gpt-6.2-sol", "openai/gpt-6.2-sol",
         "GPT-6.2 Sol", "openai/gpt-6.2-sol", "2.00", "10.00", "0.10"),
        ("gateway", "default:openai/gpt-6.2-astra", "openai/gpt-6.2-astra",
         "GPT-6.2 Astra", "openai/gpt-6.2-astra", "8.00", "40.00", "0.40"),
        ("openai-direct", "default:openai:gpt-6.2-sol", "openai/gpt-6.2-sol",
         "GPT-6.2 Sol (direct)", "gpt-6.2-sol", "2.00", "10.00", "0.10"),
        ("openai-direct", "default:openai:gpt-6.2-astra", "openai/gpt-6.2-astra",
         "GPT-6.2 Astra (direct)", "gpt-6.2-astra", "8.00", "40.00", "0.40"),
    ],
)
def test_november_17_routes_are_priced_candidates(
    offer_group, route_key, canonical_id, display_name, model_id,
    input_rate, output_rate, cache_read_rate,
):
    registry = load_model_registry()
    route = registry.route(route_key)

    assert route in registry.candidates(offer_group)
    assert (route.canonical_id, route.display_name, route.model_id) == (
        canonical_id, display_name, model_id,
    )
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id,
        channel=route.pricing_channel,
        at=datetime(2026, 11, 17, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == canonical_id
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)
    assert resolved.price.cache_read_per_mtok == Decimal(cache_read_rate)


@pytest.mark.parametrize(
    ("offer_group", "route_key", "model_id"),
    [
        ("openai-direct", "default:openai:gpt-6.1-sol", "gpt-6.1-sol"),
        (
            "anthropic-direct",
            "default:anthropic:claude-sonnet-5-5",
            "claude-sonnet-5-5",
        ),
        (
            "anthropic-direct",
            "default:anthropic:claude-haiku-5-5",
            "claude-haiku-5-5",
        ),
    ],
)
def test_latest_first_party_routes_are_offered(offer_group, route_key, model_id):
    registry = load_model_registry()
    route = registry.route(route_key)

    assert route in registry.candidates(offer_group)
    assert route.model_id == model_id


@pytest.mark.parametrize(
    ("model", "display_name", "input_rate", "output_rate"),
    [
        ("anthropic/claude-opus-5.5", "Claude Opus 5.5", "4.00", "20.00"),
        ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5", "2.00", "10.00"),
        ("openai/gpt-6.1-sol", "GPT-6.1 Sol", "2.00", "10.00"),
        ("xai/grok-4.7", "Grok 4.7", "2.00", "6.00"),
        ("moonshotai/kimi-k2.7-code", "Kimi K2.7 Code", "0.95", "4.00"),
        ("zai/glm-5.3", "GLM 5.3", "1.40", "4.40"),
    ],
)
def test_new_benchmark_candidates_are_priced_gateway_candidates(model, display_name, input_rate, output_rate):
    registry = load_model_registry()
    route = registry.route(f"default:{model}")
    assert route in registry.candidates("gateway")
    assert (route.canonical_id, route.display_name) == (model, display_name)
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 10, 7, tzinfo=timezone.utc),
    )
    assert resolved is not None and resolved.canonical_model == model
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)


@pytest.mark.parametrize(
    (
        "offer_group", "credential", "route_key", "canonical_id", "provider",
        "model_id", "pricing_channel", "at", "input_rate", "output_rate",
    ),
    [
        (
            "openai-direct", "OPENAI_API_KEY", "default:openai:gpt-6.1-terra",
            "openai/gpt-6.1-terra", "openai", "gpt-6.1-terra", "openai-api",
            datetime(2026, 10, 26, tzinfo=timezone.utc), "1.00", "5.00",
        ),
        (
            "moonshot-direct", "MOONSHOT_API_KEY",
            "default:moonshotai:kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro",
            "moonshotai", "kimi-k3.1-pro", "moonshot-api",
            datetime(2026, 10, 24, tzinfo=timezone.utc), "2.00", "10.00",
        ),
        (
            "moonshot-direct", "MOONSHOT_API_KEY",
            "default:moonshotai:kimi-k3.1-pro-highspeed",
            "moonshotai/kimi-k3.1-pro-highspeed", "moonshotai",
            "kimi-k3.1-pro-highspeed", "moonshot-api",
            datetime(2026, 10, 24, tzinfo=timezone.utc), "4.00", "20.00",
        ),
        (
            "mistral-direct", "MISTRAL_API_KEY",
            "default:mistral:mistral-small-2603", "mistral/mistral-small-4",
            "mistral", "mistral-small-2603", "mistral-api",
            datetime(2026, 10, 27, tzinfo=timezone.utc), "0.15", "0.60",
        ),
        (
            "deepinfra-direct", "DEEPINFRA_API_KEY",
            "default:deepinfra:qwen3.5-4b", "alibaba/qwen3.5-4b",
            "deepinfra", "Qwen/Qwen3.5-4B", "deepinfra-api",
            datetime(2026, 12, 20, tzinfo=timezone.utc), "0.03", "0.15",
        ),
    ],
)
def test_direct_only_routes_need_their_provider_credential(
    offer_group, credential, route_key, canonical_id, provider, model_id,
    pricing_channel, at, input_rate, output_rate,
):
    registry = load_model_registry()
    route = registry.route(route_key)

    assert (route.canonical_id, route.provider, route.model_id, route.pricing_channel) == (
        canonical_id, provider, model_id, pricing_channel,
    )
    assert route.execution_profiles == ("default",)
    assert registry.offer_groups[offer_group].credential == credential
    assert route in registry.candidates(offer_group)
    assert route in registry.reachable_candidates({credential})
    expected_routes = [route_key]
    if canonical_id == "openai/gpt-6.1-terra":
        expected_routes.insert(0, "default:openai/gpt-6.1-terra")
    assert [item.key for item in registry.model(canonical_id).routes] == expected_routes
    others = {"AI_GATEWAY_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "FIREWORKS_API_KEY", "MOONSHOT_API_KEY", "MISTRAL_API_KEY"} - {credential}
    assert route not in registry.reachable_candidates(others)

    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel, at=at,
    )
    assert resolved is not None and resolved.canonical_model == canonical_id
    assert resolved.price.input_per_mtok == Decimal(input_rate)
    assert resolved.price.output_per_mtok == Decimal(output_rate)


def moonshot_document():
    value = document()
    value["models"].append(
        {
            "canonical_id": "moonshotai/kimi-k3.1-pro",
            "display_name": "Kimi K3.1 Pro",
            "publisher": "moonshotai",
            "routes": [
                {
                    "key": "moonshot-direct:moonshotai:kimi-k3.1-pro",
                    "id": "moonshotai:kimi-k3.1-pro",
                    "provider": "moonshotai",
                    "model_id": "kimi-k3.1-pro",
                    "pricing_channel": "moonshot-api",
                    "execution_profiles": ["default"],
                }
            ],
        }
    )
    value["execution_profiles"][0]["routes"].append(
        "moonshot-direct:moonshotai:kimi-k3.1-pro"
    )
    value["offer_groups"].append(
        {
            "id": "moonshot-direct",
            "credential": "MOONSHOT_API_KEY",
            "routes": ["moonshot-direct:moonshotai:kimi-k3.1-pro"],
        }
    )
    return value


def test_moonshot_direct_offer_group_is_gated_by_its_credential():
    registry = parse_model_registry(moonshot_document())
    assert [route.id for route in registry.candidates("moonshot-direct")] == [
        "moonshotai:kimi-k3.1-pro"
    ]
    assert [
        route.id for route in registry.reachable_candidates({"MOONSHOT_API_KEY"})
    ] == ["moonshotai:kimi-k3.1-pro"]
    assert "moonshotai:kimi-k3.1-pro" not in {
        route.id
        for route in registry.reachable_candidates(
            {"AI_GATEWAY_API_KEY", "OPENAI_API_KEY"}
        )
    }


@pytest.mark.parametrize(
    "channel", ["vercel-ai-gateway", "openai-api", "aws-bedrock", "moonshot"]
)
def test_moonshot_route_rejects_any_other_pricing_channel(channel):
    value = moonshot_document()
    value["models"][1]["routes"][0]["pricing_channel"] = channel
    with pytest.raises(ModelRegistryError, match="cannot use pricing channel"):
        parse_model_registry(value)


def test_moonshot_route_needs_the_normalized_provider_name():
    # "moonshot" is accepted on catalog lookups and normalized to
    # "moonshotai"; a registry route names the normalized provider only.
    value = moonshot_document()
    value["models"][1]["routes"][0]["provider"] = "moonshot"
    with pytest.raises(ModelRegistryError, match="unknown route provider"):
        parse_model_registry(value)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("wrong_credential", "requires credential 'MOONSHOT_API_KEY'"),
        ("missing_credential", "requires credential 'MOONSHOT_API_KEY'"),
        ("foreign_route", "requires provider 'moonshotai'"),
    ],
)
def test_moonshot_direct_offer_group_contract_fails_closed(mutation, message):
    value = moonshot_document()
    group = value["offer_groups"][-1]
    if mutation == "wrong_credential":
        group["credential"] = "KIMI_API_KEY"
    elif mutation == "missing_credential":
        group["credential"] = None
    else:
        group["routes"] = ["openai-direct:openai:gpt-5.6"]
    with pytest.raises(ModelRegistryError, match=message):
        parse_model_registry(value)


def test_moonshot_route_validates_against_its_direct_catalog_price():
    value = moonshot_document()
    value["version"] = "2026-10-24"
    validate_model_registry(parse_model_registry(value), load_catalog())
    value["version"] = "2026-10-23"
    with pytest.raises(ModelRegistryError, match="no price for pricing channel"):
        validate_model_registry(parse_model_registry(value), load_catalog())


def mistral_document():
    value = document()
    route_key = "mistral-direct:mistral:mistral-small-2603"
    value["models"].append(
        {
            "canonical_id": "mistral/mistral-small-4",
            "display_name": "Mistral Small 4",
            "publisher": "mistral",
            "routes": [
                {
                    "key": route_key,
                    "id": "mistral:mistral-small-2603",
                    "provider": "mistral",
                    "model_id": "mistral-small-2603",
                    "pricing_channel": "mistral-api",
                    "execution_profiles": ["default"],
                }
            ],
        }
    )
    value["execution_profiles"][0]["routes"].append(route_key)
    value["offer_groups"].append(
        {
            "id": "mistral-direct",
            "credential": "MISTRAL_API_KEY",
            "routes": [route_key],
        }
    )
    return value


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("gateway_channel", "cannot use pricing channel"),
        ("wrong_credential", "requires credential 'MISTRAL_API_KEY'"),
        ("foreign_route", "requires provider 'mistral'"),
    ],
)
def test_mistral_direct_route_contract_fails_closed(mutation, message):
    value = mistral_document()
    parse_model_registry(value)
    if mutation == "gateway_channel":
        value["models"][1]["routes"][0]["pricing_channel"] = "vercel-ai-gateway"
    elif mutation == "wrong_credential":
        value["offer_groups"][-1]["credential"] = "AI_GATEWAY_API_KEY"
    else:
        value["offer_groups"][-1]["routes"] = ["openai-direct:openai:gpt-5.6"]
    with pytest.raises(ModelRegistryError, match=message):
        parse_model_registry(value)


@pytest.mark.parametrize(
    ("route_key", "display_name", "released"),
    [
        ("default:minimax/minimax-m3.1-flash", "MiniMax M3.1 Flash", date(2026, 10, 19)),
        ("default:mistral:mistral-small-2603", "Mistral Small 4", date(2026, 3, 16)),
    ],
)
def test_new_routes_record_release_and_name_the_model_not_the_transport(
    route_key, display_name, released,
):
    registry = load_model_registry()
    route = registry.route(route_key)

    assert route.display_name == display_name
    assert registry.model(route.canonical_id).released == released


def test_validation_rejects_canonical_drift():
    value = document()
    value["models"][0]["canonical_id"] = "other/model"
    value["models"][0]["publisher"] = "other"
    with pytest.raises(ModelRegistryError, match="canonical model"):
        validate_model_registry(parse_model_registry(value), load_catalog())


def test_validation_rejects_pricing_channel_drift():
    value = document()
    value["models"][0]["routes"][1]["pricing_channel"] = "aws-bedrock"
    with pytest.raises(ModelRegistryError, match="pricing channel"):
        validate_model_registry(parse_model_registry(value), load_catalog())


def test_registry_api_is_public():
    from metergraph_core import (
        ModelDefinition,
        ModelRegistry,
        ModelRegistryError,
        ModelRoute,
        OfferGroup,
        ReleaseDate,
        load_model_registry,
        parse_model_registry,
        validate_model_registry,
    )

    registry = load_model_registry()
    assert registry.release_date("openai/gpt-6-luna", load_catalog()) == ReleaseDate(date(2026, 9, 22), "released")
    assert registry.route("default:openai/gpt-6-luna").display_name == "GPT-6 Luna"


@pytest.mark.parametrize("model", [
    "anthropic/claude-fable-5.2", "meituan/longcat-2.5",
    "particle/particle-1", "alibaba/qwen3.8-max",
])
def test_gateway_benchmark_models_are_routable_and_priced(model):
    registry = load_model_registry()
    route = registry.route(f"default:{model}")
    assert route in registry.candidates("gateway")
    price = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 11, 10, tzinfo=timezone.utc),
    )
    assert price is not None
    assert price.canonical_model == model


def test_muse_ember_gateway_route_and_price():
    registry = load_model_registry()
    route = registry.route("default:meta/muse-ember")
    assert route in registry.candidates("gateway")
    assert route.canonical_id == "meta/muse-ember-1.0"
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 11, 10, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == "meta/muse-ember-1.0"
    assert resolved.price.input_per_mtok == Decimal("0.10")
    assert resolved.price.output_per_mtok == Decimal("0.50")


def test_terra_gateway_route_is_offered_for_analysis():
    registry = load_model_registry()
    route = registry.route("default:openai/gpt-6.1-terra")
    assert route in registry.candidates("gateway")
    assert route.canonical_id == "openai/gpt-6.1-terra"
    assert load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 11, 30, tzinfo=timezone.utc),
    ) is not None


def test_inkling_tinker_route_and_price():
    registry = load_model_registry()
    route = registry.route("default:tinker:inkling-2-small")
    assert route in registry.candidates("tinker-direct")
    assert registry.offer_groups["tinker-direct"].credential == "TINKER_API_KEY"
    assert route.model_id == "thinkingmachines/Inkling-2-Small:peft:262144"
    resolved = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 11, 10, tzinfo=timezone.utc),
    )
    assert resolved is not None
    assert resolved.canonical_model == "thinkingmachines/inkling-2-small"
    assert resolved.price.input_per_mtok == Decimal("0.30")
    assert resolved.price.output_per_mtok == Decimal("1.00")


@pytest.mark.parametrize(
    ('route_key', 'canonical_id', 'input_rate', 'output_rate'),
    [
        ('default:google/gemini-4-neon', 'google/gemini-4-neon', '3.00', '15.00'),
        ('default:openai/gpt-4.1', 'openai/gpt-4.1', '2.00', '8.00'),
        ('default:openai/gpt-5.4', 'openai/gpt-5.4', '2.50', '15.00'),
    ],
)
def test_benchmark_gateway_routes_have_prices(route_key, canonical_id, input_rate, output_rate):
    registry = load_model_registry()
    route = registry.route(route_key)
    assert route in registry.routes_for_execution_profile('default')
    assert route in registry.candidates('gateway')
    assert route.canonical_id == canonical_id
    assert route.model_id == canonical_id
    assert route.provider == 'vercel'
    price = load_catalog().snapshot.resolve_price(
        model=route.model_id, channel=route.pricing_channel,
        at=datetime(2026, 11, 19, tzinfo=timezone.utc),
    )
    assert price is not None
    assert price.price.input_per_mtok == Decimal(input_rate)
    assert price.price.output_per_mtok == Decimal(output_rate)


@pytest.mark.parametrize('explicit_routes', [False, True])
def test_identity_only_models_do_not_expand_execution_choices(explicit_routes):
    value = document()
    before = parse_model_registry(value)
    identity = {'canonical_id': 'example/archive', 'display_name': 'Archive', 'publisher': 'example', 'released': '2025-01-01'}
    if explicit_routes:
        identity['routes'] = []
    value['models'].append(identity)
    registry = parse_model_registry(value)
    assert registry.model('example/archive').routes == ()
    assert registry.release_date('example/archive', load_catalog()) == ReleaseDate(date(2025, 1, 1), 'released')
    assert registry.routes == before.routes
    assert registry.routes_for_execution_profile('default') == before.routes_for_execution_profile('default')
    for group in before.offer_groups:
        assert registry.candidates(group) == before.candidates(group)
    credentials = {'OPENAI_API_KEY', 'AI_GATEWAY_API_KEY'}
    assert registry.reachable_candidates(credentials) == before.reachable_candidates(credentials)
    validate_model_registry(registry, load_catalog())


@pytest.mark.parametrize('routes', [None, {}, 'route'])
def test_identity_only_models_still_reject_invalid_route_types(routes):
    value = document()
    value['models'].append({'canonical_id': 'example/archive', 'display_name': 'Archive', 'publisher': 'example', 'routes': routes})
    with pytest.raises(ModelRegistryError, match='routes must be a list'):
        parse_model_registry(value)


@pytest.mark.parametrize('group', ['execution_profiles', 'offer_groups'])
def test_identity_only_model_does_not_satisfy_an_executable_route_reference(group):
    value = document()
    value['models'].append({'canonical_id': 'example/archive', 'display_name': 'Archive', 'publisher': 'example', 'routes': []})
    value[group][0]['routes'].append('example/archive')
    with pytest.raises(ModelRegistryError, match='unknown route'):
        parse_model_registry(value)


def test_open_weight_identities_do_not_imply_hosted_api_routes():
    registry = load_model_registry()
    for model_id in (
        "alibaba/qwen3.8-27b", "alibaba/qwen3.5-9b", "alibaba/qwen3.5-2b",
    ):
        model = registry.models[model_id]
        assert model.display_name
        assert model.routes == ()
    assert registry.models["alibaba/qwen3.8-27b"] != registry.models["alibaba/qwen3.8-flash"]


# document()'s model, served by the Vercel gateway and by OpenAI directly.
SOL = "openai/gpt-5.6-sol"
SIBLING = "openai/judge-test-sibling"
GOOGLE = "google/judge-test-model"
MOONSHOT = "moonshotai/judge-test-model"
# Published by the gateway's host, so host and publisher can be told apart.
VERCEL = "vercel/judge-test-model"
JUDGES = (SOL, SIBLING, GOOGLE, MOONSHOT, VERCEL)
PUBLISHERS = {SIBLING: "openai", GOOGLE: "google", MOONSHOT: "moonshotai", VERCEL: "vercel"}
ARGUMENTS = ("models_to_judge", "available_models", "preferred_judges")


def judge_registry():
    value = document()
    value["models"] += [
        {"canonical_id": model_id, "display_name": model_id, "publisher": publisher}
        for model_id, publisher in PUBLISHERS.items()
    ]
    return parse_model_registry(value)


@pytest.mark.parametrize(
    ("graded", "available", "preferred", "expected"),
    [
        # Every graded model's publisher is excluded.
        ([SOL, GOOGLE], JUDGES, JUDGES, MOONSHOT),
        ([SOL, GOOGLE, MOONSHOT], JUDGES, JUDGES, VERCEL),
        # A different model from a graded publisher is excluded.
        ([SOL], JUDGES, [SIBLING, GOOGLE], GOOGLE),
        # Preference order is the only ranking; unavailable ones are skipped.
        ([SOL], JUDGES, [MOONSHOT, GOOGLE], MOONSHOT),
        ([SOL], {SOL, GOOGLE}, [MOONSHOT, GOOGLE], GOOGLE),
        # Hosting is not publishing, in either direction.
        ([SOL], JUDGES, [VERCEL], VERCEL),
        ([VERCEL], JUDGES, [SOL], SOL),
        # No eligible, available preference.
        ([SOL, GOOGLE], JUDGES, [SIBLING, GOOGLE], None),
        ([SOL], [SOL, SIBLING], [SIBLING, GOOGLE], None),
        ([SOL], JUDGES, [], None),
    ],
)
def test_select_judge(graded, available, preferred, expected):
    selected = judge_registry().select_judge(
        models_to_judge=graded, available_models=available, preferred_judges=preferred
    )
    assert selected == expected


def test_select_judge_reads_the_definition_publisher():
    # A registry built directly, not parsed, may record a publisher that is
    # not its canonical ID's prefix; the definition's publisher decides.
    registry = judge_registry()
    relabeled = replace(registry.models[GOOGLE], publisher="openai")
    registry = replace(registry, models=MappingProxyType({**registry.models, GOOGLE: relabeled}))
    assert registry.select_judge(
        models_to_judge=[SOL], available_models=JUDGES, preferred_judges=[GOOGLE, MOONSHOT]
    ) == MOONSHOT


@pytest.mark.parametrize("argument", ARGUMENTS)
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([SOL, "example/unknown-model"], "unknown canonical"),
        # Route keys, route IDs and provider wire IDs are not canonical IDs.
        ([SOL, "gateway:openai/gpt-5.6-sol"], "unknown canonical"),
        ([SOL, "openai:gpt-5.6"], "unknown canonical"),
        ([SOL, "gpt-5.6"], "unknown canonical"),
        ([SOL, None], "unknown canonical"),
        (GOOGLE, "must be a collection"),
    ],
)
def test_select_judge_rejects_non_canonical_arguments(argument, value, message):
    arguments = {name: [SOL] for name in ARGUMENTS} | {argument: value}
    with pytest.raises(ModelRegistryError, match=f"{argument}:? {message}"):
        judge_registry().select_judge(**arguments)


def test_select_judge_works_on_the_bundled_registry():
    registry = load_model_registry()
    graded = "anthropic/claude-opus-5"
    judge = next(m for m, d in registry.models.items() if d.publisher != "anthropic")
    assert registry.select_judge(
        models_to_judge=[graded], available_models=[judge, graded], preferred_judges=[graded, judge]
    ) == judge


def test_select_judge_excludes_the_publisher_of_a_route_less_graded_model():
    # A recorded run of an older model names it by canonical ID; the registry
    # knows its publisher without offering a route to it.
    registry = load_model_registry()
    graded = "openai/gpt-4o"
    assert registry.models[graded].publisher == "openai"
    assert registry.models[graded].routes == ()
    judges = ["openai/gpt-5.6-luna", "anthropic/claude-sonnet-5"]
    assert registry.select_judge(
        models_to_judge=[graded], available_models=judges, preferred_judges=judges
    ) == "anthropic/claude-sonnet-5"


@pytest.mark.parametrize(("model_id", "options", "expected"), [
    (SOL, {"profile": "bedrock"}, SOL),  # Identity does not require a route.
    ("openai:gpt-5.6", {"profile": "default"}, SOL),
    ("gpt-5.6", {"profile": "default"}, SOL),
    ("us.anthropic.claude-sonnet-5", {"profile": "bedrock"}, "anthropic/claude-sonnet-5"),
    ("anthropic/claude-opus-4-8", {}, "anthropic/claude-opus-4.8"),
    ("anthropic/claude-sonnet-5-5", {}, "anthropic/claude-sonnet-5.5"),
    ("anthropic/claude-opus-4-8", {"provider": "vercel"}, "anthropic/claude-opus-4.8"),
    ("claude-opus-4-8", {"provider": "anthropic"}, "anthropic/claude-opus-4.8"),
    ("openai/gpt-4o", {}, "openai/gpt-4o"),
    ("gpt-4o-2024-08-06", {"provider": "openai"}, "openai/gpt-4o"),
])
def test_resolve_model_identity(model_id, options, expected):
    assert load_model_registry().resolve_model_id(model_id, catalog=load_catalog(), **options) == expected


@pytest.mark.parametrize(("model_id", "options"), [
    ("us.anthropic.claude-sonnet-5", {"profile": "default", "provider": "bedrock"}),
    ("gpt-4o-2024-08-06", {}),  # No provider scan for a bare alias.
    ("anthropic/claude-opus-4-8", {"catalog": None}),
    ("example/unregistered", {}),
    ("", {}),
    (None, {}),
])
def test_resolve_model_identity_rejects_missing_context_and_unknown_ids(model_id, options):
    with pytest.raises(ModelRegistryError):
        load_model_registry().resolve_model_id(model_id, **({"catalog": load_catalog()} | options))


def test_resolve_model_identity_rejects_ambiguous_routes():
    registry = judge_registry()
    direct = registry.route("openai-direct:openai:gpt-5.6")
    duplicate = replace(direct, key="another-route", canonical_id=GOOGLE)
    registry = replace(registry, routes={**registry.routes, duplicate.key: duplicate})
    with pytest.raises(ModelRegistryError, match="ambiguous"):
        registry.resolve_model_id(direct.model_id)


def test_resolve_model_identity_prefers_the_full_catalog_alias():
    from types import SimpleNamespace

    # A namespaced alias is not interchangeable with its stripped spelling.
    catalog = SimpleNamespace(canonical_model_id=lambda provider, name: {
        ("openai", "openai/legacy"): GOOGLE,
        ("openai", "legacy"): SOL,
    }.get((provider, name), name))
    assert judge_registry().resolve_model_id("openai/legacy", catalog=catalog) == GOOGLE
