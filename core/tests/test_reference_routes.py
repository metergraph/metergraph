from datetime import datetime, timezone

from metergraph_core import load_catalog

AT = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_reference_route_resolves_bare_name_to_live_gateway_wire():
    catalog = load_catalog()
    route = catalog.resolve_reference_route(
        model="MiniMax-M3.1-Flash", target_channel="vercel-ai-gateway",
        captured_at=AT, executed_at=AT,
    )
    assert route.status == "resolved"
    assert route.canonical_model == "minimax/minimax-m3.1-flash"
    assert route.wire_model == "minimax/minimax-m3.1-flash"


def test_unknown_captured_identity_is_never_treated_as_a_wire():
    route = load_catalog().resolve_reference_route(
        model="example/no-such-model", target_channel="vercel-ai-gateway",
        captured_at=AT, executed_at=AT,
    )
    assert route.status == "unavailable"
    assert route.wire_model is None


def test_live_alias_never_replaces_the_model_captured_before_handoff():
    route = load_catalog().resolve_reference_route(
        model="deepseek/deepseek-v3.1", source_channel="vercel-ai-gateway",
        target_channel="vercel-ai-gateway", captured_at="2026-11-01T00:00:00Z",
        executed_at=AT,
    )
    assert route.canonical_model == "deepseek/deepseek-v3.1"
    assert route.status == "unavailable"
    assert route.wire_model is None


def test_live_alias_is_resolved_at_capture_time_when_source_is_known():
    route = load_catalog().resolve_reference_route(
        model="deepseek/deepseek-v3.1", source_channel="vercel-ai-gateway",
        target_channel="vercel-ai-gateway", captured_at=AT, executed_at=AT,
    )
    assert (route.status, route.canonical_model, route.wire_model) == (
        "resolved", "deepseek/v3.1", "deepseek/deepseek-v3.1",
    )


def test_missing_source_or_time_does_not_guess_a_moved_identity():
    catalog = load_catalog()
    for source, captured in [(None, AT), ("vercel-ai-gateway", None), (None, None)]:
        route = catalog.resolve_reference_route(
            model="deepseek/deepseek-v3.1", source_channel=source,
            target_channel="vercel-ai-gateway", captured_at=captured, executed_at=AT,
        )
        assert route.status == "ambiguous"
        assert route.wire_model is None


def _synthetic_catalog(*, target_aliases, target_price, source_alias=None, source_price=None):
    from metergraph_core import load_catalog_document
    aliases = source_alias or [{"provider": "example", "alias": "source-name", "channel": "example-api"}]
    document = {
        "version": "test", "currency": "USD", "pricing_verified_at": "2026-01-01",
        "models": [{
            "canonical_id": "example/model", "publisher": "example",
            "aliases": aliases + target_aliases,
            "prices": [
                {"channel": "example-api", "region": "global", "effective_from": "2026-01-01", "input_per_mtok": 1, "output_per_mtok": 1, "source_url": "https://example.com/prices", **(source_price or {})},
                {"channel": "vercel-ai-gateway", "region": "global", "effective_from": "2026-01-01", "input_per_mtok": 1, "output_per_mtok": 1, "source_url": "https://example.com/prices", **target_price},
            ],
        }],
    }
    return load_catalog_document(document)


def test_an_ended_target_price_never_enables_a_route():
    catalog = _synthetic_catalog(
        target_aliases=[{"provider": "vercel", "alias": "example/model", "channel": "vercel-ai-gateway"}],
        target_price={"effective_to": "2026-11-01"},
    )
    result = catalog.resolve_reference_route(model="source-name", source_channel="example-api", captured_at=AT, target_channel="vercel-ai-gateway", executed_at=AT)
    assert result.status == "unavailable"
    assert result.wire_model is None


def test_gateway_wire_must_be_an_explicit_usable_model_id():
    catalog = _synthetic_catalog(
        target_aliases=[{"provider": "vercel", "alias": "source-name", "channel": "vercel-ai-gateway"}],
        target_price={},
    )
    result = catalog.resolve_reference_route(model="source-name", source_channel="example-api", captured_at=AT, target_channel="vercel-ai-gateway", executed_at=AT)
    assert result.status == "unavailable"
    assert result.wire_model is None


def test_invalid_capture_time_does_not_abort_reference_screening():
    route = load_catalog().resolve_reference_route(
        model="MiniMax-M3.1-Flash", target_channel="vercel-ai-gateway",
        captured_at="not-a-time", executed_at=AT,
    )
    assert route.status == "unavailable"
    assert route.reason == "invalid_time"


def test_region_specific_wire_and_missing_region_are_distinguished():
    catalog = load_catalog()
    kwargs = dict(model="openai.gpt-6-sol", source_channel="aws-bedrock",
                  target_channel="aws-bedrock", captured_at=AT, executed_at=AT)
    unspecified = catalog.resolve_reference_route(**kwargs)
    assert unspecified.status == "unavailable"
    assert unspecified.reason == "region"
    for region in ("us-east-1", "US-EAST-1"):
        route = catalog.resolve_reference_route(**kwargs, region=region)
        assert route.status == "resolved"
        assert route.wire_model == "openai.gpt-6-sol"


def test_ended_source_price_still_identifies_a_model():
    catalog = _synthetic_catalog(
        target_aliases=[{"provider": "vercel", "alias": "example/model", "channel": "vercel-ai-gateway"}],
        target_price={}, source_price={"effective_to": "2026-11-01"},
    )
    result = catalog.resolve_reference_route(model="source-name", source_channel="example-api", captured_at=AT, target_channel="vercel-ai-gateway", executed_at=AT)
    assert result.status == "resolved"
    assert result.wire_model == "example/model"


def test_target_region_ambiguity_is_rejected_when_source_is_unambiguous():
    route = load_catalog().resolve_reference_route(
        model="gpt-6-sol", source_channel="openai-api", captured_at=AT,
        target_channel="aws-bedrock", executed_at=AT,
    )
    assert route.status == "unavailable"
    assert route.reason == "region"
    assert route.wire_model is None
