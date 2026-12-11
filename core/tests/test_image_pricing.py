from datetime import datetime, timezone
from decimal import Decimal

from metergraph_core import ModelUsage, ImageModelUsage, ImageCostResult, CostResult, load_catalog

AT = datetime(2026, 12, 10, tzinfo=timezone.utc)


def test_direct_image_usage_is_priced_by_modality():
    catalog = load_catalog(region="global")
    usage = ImageModelUsage(input_tokens=300, output_tokens=2000, image_operation="images.edit",
                       input_text_tokens=100, input_image_tokens=200,
                       output_text_tokens=0, output_image_tokens=2000)
    result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
    assert result.price.input_per_mtok is None and result.price.output_per_mtok is None
    assert result.status == "priced"
    assert result.cost_usd == Decimal("0.06210000")
    assert result.components.input_usd + result.components.output_usd == result.cost_usd
    assert result.image_cost_components == {"input_text": Decimal("0.00050000"), "input_image": Decimal("0.00160000"), "output_text": Decimal("0E-8"), "output_image": Decimal("0.06000000")}


def test_missing_or_inconsistent_image_breakdown_never_gets_text_rate():
    catalog = load_catalog(region="global")
    for usage in (
        ImageModelUsage(input_tokens=300, output_tokens=2000),
        ImageModelUsage(input_tokens=300, output_tokens=2000, input_text_tokens=100,
                   input_image_tokens=201, output_text_tokens=0, output_image_tokens=2000),
    ):
        result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
        assert result.status == "unpriced"
        assert result.cost_usd is None


def test_image_model_never_falls_back_to_text_pricing_for_unsupported_tier_or_cached_usage():
    catalog = load_catalog(region="global")
    base = dict(input_tokens=300, output_tokens=2000, image_operation="images.edit", input_text_tokens=100,
                input_image_tokens=200, output_text_tokens=0, output_image_tokens=2000)
    for extra in ({"batch": True}, {"service_tier": "flex"}, {"cache_read_tokens": 10}):
        result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api",
                                        at=AT, usage=ImageModelUsage(**base, **extra))
        assert result.status == "unpriced" and result.cost_usd is None


def test_normalized_image_record_uses_modality_dimensions():
    from metergraph_core import price_call_from_record
    row = {"provider": "openai", "model": "gpt-image-2", "endpoint": "images.edit", "image_origin": "openai-api", "ts": AT,
           "input_tokens": 300, "output_tokens": 2000,
           "image_usage": {"input_text_tokens": 100, "input_image_tokens": 200,
                           "output_text_tokens": 0, "output_image_tokens": 2000}}
    result = price_call_from_record(row, catalog=load_catalog(region="global"))
    assert result.status == "priced" and result.cost_usd == Decimal("0.06210000")


def test_image_record_rejects_unknown_routes_errors_and_unrelated_models():
    from metergraph_core import price_call_from_record
    catalog = load_catalog(region="global")
    row = {"provider": "openai", "model": "gpt-image-2", "endpoint": "images.edit", "image_origin": "openai-api", "ts": AT,
           "input_tokens": 300, "output_tokens": 2000,
           "image_usage": {"input_text_tokens": 100, "input_image_tokens": 200,
                           "output_text_tokens": 0, "output_image_tokens": 2000}}
    for changes in ({"image_origin": None}, {"image_origin": "proxy"}, {"provider": "openrouter"}, {"model": "gpt-4o-mini"},
                    {"usage_complete": False}, {"error": True}, {"stream": True},
                    {"image_usage": {"input_text_tokens": 100}}):
        result = price_call_from_record({**row, **changes}, catalog=catalog)
        assert result.status == "unpriced" and result.cost_usd is None


def test_image_price_requires_explicit_direct_image_operation():
    catalog = load_catalog(region="global")
    usage = ImageModelUsage(input_tokens=300, output_tokens=2000, input_text_tokens=100,
                       input_image_tokens=200, output_text_tokens=0, output_image_tokens=2000)
    result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
    assert result.status == "unpriced" and result.cost_usd is None


def test_catalog_rejects_invalid_image_rate_schedule():
    import copy
    import pytest
    from metergraph_core import CatalogError, parse_catalog
    document = copy.deepcopy(load_catalog(region="global").document)
    model = next(m for m in document['models'] if m['canonical_id'] == 'openai/gpt-image-2')
    rates = model['prices'][0]['rules']['image_token_rates']
    for invalid in ({'input_text': 5}, {'input_text': 5, 'input_image': -8, 'output_text': 10, 'output_image': 30}, {'input_text': 5, 'input_image': 8, 'output_text': 10, 'output_image': 30}):
        model['prices'][0]['rules']['image_token_rates'] = invalid
        with pytest.raises(CatalogError):
            parse_catalog(document)
    model['prices'][0]['rules']['image_token_rates'] = rates


def test_image_rounding_never_creates_negative_cost_components():
    import copy
    from metergraph_core import load_catalog_document
    document = copy.deepcopy(load_catalog(region="global").document)
    model = next(m for m in document['models'] if m['canonical_id'] == 'openai/gpt-image-2')
    model['prices'][0]['rules']['image_token_rates'] = {key: 0.0051 for key in ('input_text', 'input_image', 'output_text', 'output_image')}
    model['prices'][0]['rules']['image_output_only'] = False
    catalog = load_catalog_document(document, region="global")
    usage = ImageModelUsage(input_tokens=2, output_tokens=2, image_operation="images.edit", input_text_tokens=1,
                       input_image_tokens=1, output_text_tokens=1, output_image_tokens=1)
    result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
    assert result.status == "priced"
    assert all(value >= 0 for value in result.image_cost_components.values())
    assert sum(result.image_cost_components.values()) == result.cost_usd


def test_direct_image_output_total_is_inferred_only_when_model_contract_allows_it():
    catalog = load_catalog(region="global")
    usage = ImageModelUsage(input_tokens=300, output_tokens=2000, image_operation="images.generate",
                       input_text_tokens=100, input_image_tokens=200)
    result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
    assert result.status == "priced" and result.cost_usd == Decimal("0.06210000")
    assert result.image_cost_components['output_image'] == Decimal("0.06000000")
    assert result.image_cost_components['output_text'] == 0
    assert result.image_usage_inferred == ('output_text_tokens', 'output_image_tokens')


def test_unpriced_when_nonzero_text_output_rate_is_unavailable():
    catalog = load_catalog(region="global")
    usage = ImageModelUsage(input_tokens=300, output_tokens=2000, image_operation="images.generate",
                       input_text_tokens=100, input_image_tokens=200, output_text_tokens=1, output_image_tokens=1999)
    result = catalog.calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=usage)
    assert result.status == "unpriced" and result.cost_usd is None


def test_text_usage_and_result_types_remain_free_of_image_fields():
    from dataclasses import fields
    assert not any(field.name.startswith("image_") or field.name in {"input_text_tokens", "input_image_tokens", "output_text_tokens", "output_image_tokens"} for field in fields(ModelUsage))
    assert not any(field.name.startswith("image_") for field in fields(CostResult))
    result = load_catalog().calculate_cost(model="gpt-image-2", provider="openai", channel="openai-api", at=AT, usage=ModelUsage(input_tokens=0, output_tokens=0))
    assert result.status == "unpriced" and isinstance(result, ImageCostResult)
