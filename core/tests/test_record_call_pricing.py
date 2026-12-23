from decimal import Decimal

import pytest
from metergraph_core import price_call_from_record


AT = '2026-11-18T12:00:00Z'


def record(**extra):
    return {'provider': 'perplexity', 'model': 'perplexity/sonar', 'retrieval_api': 'agent',
            'search_type': 'web', 'web_search_calls': 3, 'input_tokens': 1000,
            'output_tokens': 100, 'ts': AT, **extra}


@pytest.mark.parametrize('kind, fee', [('web', '.0075'), ('fast', '.003')])
def test_sdk_agent_record_selects_channel_and_operation(kind, fee):
    result = price_call_from_record(record(search_type=kind))
    assert result.token_cost.price.pricing_channel == 'perplexity-agent-api'
    assert result.token_cost.cost_usd == Decimal('.0005')
    assert result.retrieval_cost_usd == Decimal(fee)
    assert result.cost_usd == Decimal(fee) + Decimal('.0005')
    assert result.search_units == 3 and result.status == 'priced'


@pytest.mark.parametrize('extra', [{'search_type': None}, {'search_type': 'unknown'},
    {'web_search_calls': None}, {'web_search_calls': True}, {'web_search_calls': -1}, {'web_search_calls': 1.5}])
def test_agent_unknown_usage_never_returns_tokens_as_a_complete_total(extra):
    result = price_call_from_record(record(**extra))
    assert result.status == 'partial' and result.cost_usd is None
    assert result.known_subtotal_usd == Decimal('.0005')
    assert result.retrieval_cost_usd is None


def test_zero_agent_searches_need_no_search_type():
    result = price_call_from_record(record(web_search_calls=0, search_type=None))
    assert result.cost_usd == Decimal('.0005') and result.search_units == 0


@pytest.mark.parametrize('tier,total,applied', [
    (None, '.00178790', 'standard'), ('default', '.00178790', 'standard'),
    ('auto', '.00178790', 'standard'), ('standard', '.00178790', 'standard'),
    ('priority', '.00357579', 'priority'), ('fast', '.00357579', 'priority'),
    ('flex', '.00089395', 'flex'),
])
def test_perplexity_luna_cache_reads_and_writes_replace_input_charges(tier, total, applied):
    result = price_call_from_record(record(
        model='openai/gpt-6-luna', ts='2026-12-21T12:00:00Z',
        input_tokens=25_255, output_tokens=100, cache_read_tokens=12_337,
        cache_write_tokens=12_909, web_search_calls=0, service_tier=tier,
    ))
    assert result.status == 'priced'
    assert result.token_cost.price.pricing_channel == 'perplexity-agent-api'
    assert result.cost_usd == Decimal(total)
    assert result.token_cost.applied_rate == applied


@pytest.mark.parametrize('tier,inputs,total', [
    ('priority', 272000, '.05447900'), ('priority', 272001, '.10890840'),
    ('flex', 272000, '.01361975'), ('flex', 272001, '.02722710'),
])
def test_perplexity_luna_tiers_compose_with_long_context_without_scaling_search(tier, inputs, total):
    result = price_call_from_record(record(
        model='openai/gpt-6-luna', ts='2026-12-21T12:00:00Z',
        input_tokens=inputs, cache_read_tokens=200, cache_write_tokens=300,
        service_tier=tier, requested_service_tier='flex' if tier == 'priority' else 'priority',
    ))
    assert result.status == 'priced'
    assert result.token_cost.cost_usd == Decimal(total)
    assert result.retrieval_cost_usd == Decimal('.0075')
    assert result.cost_usd == Decimal(total) + Decimal('.0075')


@pytest.mark.parametrize('extra', [
    {'ts': '2026-12-20T12:00:00Z'}, {'retrieval_api': 'sonar'},
    {'service_tier': 'deferred'}, {'service_tier': 'future-tier'},
    {'output_tokens': None},
])
def test_perplexity_tiers_do_not_hide_unknown_prices_or_usage(extra):
    result = price_call_from_record(record(
        **{'model': 'openai/gpt-6-luna', 'ts': '2026-12-21T12:00:00Z',
           'service_tier': 'priority', **extra}))
    assert result.status != 'priced' and result.cost_usd is None


def test_agent_metadata_does_not_reprice_legacy_sonar():
    result = price_call_from_record(record(retrieval_api='sonar'))
    assert result.token_cost.price.pricing_channel == 'perplexity-api'
    assert result.status != 'priced' and result.cost_usd is None


@pytest.mark.parametrize('provider, model, usage, fee', [
    ('openai', 'gpt-5.4-mini', {'web_search_calls': 2}, '.02'),
    ('anthropic', 'claude-sonnet-4-6', {'server_tool_use': {'web_search_requests': 2}}, '.02'),
    ('google', 'gemini-3.8-flash', {'grounding_queries': 2, 'grounded_prompt': 1}, '.028'),
    ('vertex-ai', 'gemini-3.8-flash', {'grounding_queries': 2, 'grounded_prompt': 1}, '.028'),
])
def test_normalized_provider_records_share_the_call_pricer(provider, model, usage, fee):
    result = price_call_from_record({'provider': provider, 'model': model, 'input_tokens': 1000, 'output_tokens': 100, 'ts': AT, **usage})
    assert result.status == 'priced'
    assert result.retrieval_cost_usd == Decimal(fee) and result.search_units == 2
    assert result.cost_usd == result.token_cost.cost_usd + Decimal(fee)


def test_old_google_grounding_has_prompt_units_not_query_prices():
    result = price_call_from_record({'provider': 'google', 'model': 'gemini-2.5-flash', 'input_tokens': 1000, 'output_tokens': 100, 'ts': AT, 'grounding_queries': 2, 'grounded_prompt': 1})
    assert result.retrieval[0].operation == 'google_search_grounded_prompt'
    assert result.search_units == 1
    assert result.cost_usd is None and result.status == 'partial'
    assert result.retrieval_cost_usd is None


@pytest.mark.parametrize('tier', ['priority', 'flex'])
def test_record_keeps_unsupported_processing_tiers_explicitly_partial(tier):
    result = price_call_from_record(record(service_tier=tier))
    assert result.cost_usd is None and result.status == 'partial'
    assert 'service_tier' in result.missing_dimensions


def test_record_can_compose_an_existing_token_result_without_changing_totals():
    from metergraph_core import load_catalog, ModelUsage
    loaded = load_catalog()
    row = {'provider': 'openai', 'model': 'gpt-5.4-mini', 'ts': AT, 'input_tokens': 1000, 'output_tokens': 100, 'web_search_calls': 2}
    tokens = loaded.calculate_cost(provider='openai', model=row['model'], at=AT, usage=ModelUsage(input_tokens=1000, output_tokens=100))
    standalone = price_call_from_record(row, catalog=loaded)
    composed = price_call_from_record(row, catalog=loaded, token_cost=tokens)
    assert standalone == composed


def test_null_counter_preserves_native_server_search_usage():
    result = price_call_from_record({'provider': 'anthropic', 'model': 'claude-sonnet-4-6',
        'ts': AT, 'input_tokens': 1000, 'output_tokens': 100,
        'server_tool_use': {'web_search_requests': 2}, 'web_search_calls': None})
    assert result.search_units == 2
    assert result.retrieval_cost_usd == Decimal('.02')
    assert result.status == 'priced'


@pytest.mark.parametrize('provider,model,search,fee', [
    ('openai', 'gpt-5.4-mini', {'web_search_calls': 2}, '.02'),
    ('google', 'gemini-3.8-flash', {'grounding_queries': 2, 'grounded_prompt': 1}, '.028'),
    ('vertex-ai', 'gemini-3.8-flash', {'grounding_queries': 2, 'grounded_prompt': 1}, '.028'),
])
def test_served_flex_discounts_tokens_without_discounting_search(provider, model, search, fee):
    from metergraph_core import load_catalog, ModelUsage
    loaded = load_catalog()
    row = dict(provider=provider, model=model, ts=AT, input_tokens=1000, output_tokens=100,
               cache_read_tokens=200, service_tier='flex', **search)
    standard = price_call_from_record({**row, 'service_tier': 'standard'}, catalog=loaded)
    # Hosted ingestion supplies an already calculated standard token result.
    for supplied in (None, standard.token_cost):
        flex = price_call_from_record(row, catalog=loaded, token_cost=supplied)
        assert flex.status == 'priced'
        assert flex.retrieval_cost_usd == Decimal(fee)
        assert flex.token_cost.components.input_usd == standard.token_cost.components.input_usd / 2
        assert flex.token_cost.components.output_usd == standard.token_cost.components.output_usd / 2
        assert flex.token_cost.components.cache_read_usd == standard.token_cost.components.cache_read_usd / 2
        assert flex.cost_usd == flex.token_cost.cost_usd + Decimal(fee)


@pytest.mark.parametrize('served', ['default', 'standard', None])
def test_requested_flex_does_not_discount_standard_or_unknown_delivery(served):
    row = dict(provider='openai', model='gpt-5.4-mini', ts=AT, input_tokens=1000,
               output_tokens=100, requested_service_tier='flex', service_tier=served)
    actual = price_call_from_record(row)
    standard = price_call_from_record({**row, 'requested_service_tier': None})
    assert actual == standard


def test_anthropic_flex_is_not_assumed_to_be_discounted():
    result = price_call_from_record(dict(provider='anthropic', model='claude-sonnet-4-6',
        ts=AT, input_tokens=1000, output_tokens=100, service_tier='flex'))
    assert result.status == 'partial' and result.cost_usd is None
    assert 'service_tier' in result.missing_dimensions


def test_flex_preserves_unknown_token_usage_as_partial():
    result = price_call_from_record(dict(provider='vertex-ai', model='gemini-3.8-flash',
        ts=AT, input_tokens=1000, output_tokens=None, service_tier='flex'))
    assert result.status == 'partial' and result.cost_usd is None
    assert 'output_tokens' in result.missing_dimensions


def test_flex_applies_after_effective_date_and_long_context_resolution():
    row = dict(provider='vertex-ai', model='gemini-3.8-flash',
        ts='2027-01-02T12:00:00Z', input_tokens=1000, output_tokens=100, service_tier='flex')
    result = price_call_from_record(row)
    assert result.cost_usd == Decimal('.001125')


def test_normalized_usage_does_not_silently_accept_unknown_tiers():
    from metergraph_core import load_catalog, ModelUsage
    result = load_catalog().calculate_cost(provider='anthropic', model='claude-sonnet-4-6',
        at=AT, usage=ModelUsage(input_tokens=1000, output_tokens=100, service_tier='flex'))
    assert result.status == 'partial' and 'unsupported_service_tier' in result.reasons


@pytest.mark.parametrize('provider,response', [
    ('openai', {'id': 'resp_synthetic', 'model': 'gpt-5.4-mini', 'object': 'response',
        'service_tier': 'flex', 'output': [], 'usage': {'input_tokens': 1000, 'output_tokens': 100}}),
    ('vertex-ai', {'modelVersion': 'gemini-3.8-flash', 'usageMetadata': {
        'promptTokenCount': 1000, 'candidatesTokenCount': 100, 'trafficType': 'ON_DEMAND_FLEX'}}),
])
def test_native_response_entrypoint_prices_served_flex(provider, response):
    from metergraph_core import cost_from_response
    result = cost_from_response(provider, response, at=AT)
    row = price_call_from_record(dict(provider=provider, model=response.get('model') or response['modelVersion'],
        ts=AT, input_tokens=1000, output_tokens=100, service_tier='flex'))
    assert result.status == 'priced'
    assert result.cost_usd == row.token_cost.cost_usd


@pytest.mark.parametrize('tier', ['standard', 'flex'])
def test_sdk_vertex_resource_name_resolves_native_channel(tier):
    from metergraph_core import load_catalog, ModelUsage
    loaded = load_catalog()
    model = 'projects/example-project/locations/global/publishers/google/models/gemini-3.8-flash'
    row = dict(provider='google', model=model, ts=AT, input_tokens=11, output_tokens=6, service_tier=tier)
    unknown = loaded.calculate_cost(provider='google', model=model, at=AT, usage=ModelUsage(input_tokens=11, output_tokens=6))
    for supplied in (None, unknown):
        result = price_call_from_record(row, catalog=loaded, token_cost=supplied)
        assert result.status == 'priced'
        assert result.token_cost.canonical_model == 'google/gemini-3.8-flash'
        assert result.token_cost.price.pricing_channel == 'google-vertex-ai'
        assert result.cost_usd == (Decimal('.00001538') if tier == 'flex' else Decimal('.00003075'))


@pytest.mark.parametrize('inputs', [272000, 272001])
def test_openai_flex_respects_the_batch_long_context_exception(inputs):
    row = dict(provider='openai', model='gpt-5.5-pro', ts=AT,
               input_tokens=inputs, output_tokens=1000)
    batch = price_call_from_record({**row, 'batch': True, 'service_tier': 'batch'})
    flex = price_call_from_record({**row, 'service_tier': 'flex'})
    assert flex.status == batch.status == 'priced'
    assert flex.token_cost.components == batch.token_cost.components
    assert flex.cost_usd == Decimal(inputs) * Decimal('.000015') + Decimal('.09')


@pytest.mark.parametrize('provider,model,expected_model,expected_channel', [
    ('google', 'projects/example-project/locations/global/publishers/google/models/gemini-3.8-flash', 'gemini-3.8-flash', 'google-vertex-ai'),
    ('vertex-ai', 'gemini-3.8-flash', 'gemini-3.8-flash', 'google-vertex-ai'),
    ('google', 'gemini-3.8-flash', 'gemini-3.8-flash', 'google-api'),
    ('openai', 'projects/example-project/locations/global/publishers/google/models/gemini-3.8-flash', 'projects/example-project/locations/global/publishers/google/models/gemini-3.8-flash', 'openai-api'),
])
def test_provider_model_identity_preserves_unrelated_model_names(provider, model, expected_model, expected_channel):
    from metergraph_core.providers import model_identity
    assert model_identity(provider, model) == (expected_model, expected_channel)


@pytest.mark.parametrize('tier, batch, expected', [(None, False, 'standard'), ('default', False, 'standard'),
    ('flex', False, 'flex'), ('priority', False, 'priority'), ('batch', True, 'batch')])
def test_cost_reports_the_rate_it_actually_applied_without_a_served_tier_guess(tier, batch, expected):
    row = dict(provider='openai', model='gpt-6-sol', ts='2026-12-05T12:00:00Z',
               input_tokens=1000, output_tokens=100, service_tier=tier, batch=batch)
    result = price_call_from_record(row)
    assert result.status == 'priced'
    assert result.token_cost.applied_rate == expected
    assert row['service_tier'] == tier


def test_off_peak_rate_context_comes_from_the_same_pricing_calculation():
    row = dict(provider='deepseek', model='deepseek-flash', ts='2026-12-05T01:00:00Z',
               input_tokens=1000, output_tokens=100)
    result = price_call_from_record(row)
    assert result.status == 'priced'
    assert result.token_cost.applied_rate == 'off_peak'


def test_unsupported_rate_has_no_applied_rate_context():
    result = price_call_from_record(dict(provider='anthropic', model='claude-sonnet-4-6',
        ts=AT, input_tokens=1000, output_tokens=100, service_tier='flex'))
    assert result.token_cost.applied_rate is None
@pytest.mark.parametrize('model', ['gemini-4-argon', 'gemini-4-hydrogen', 'gemini-4-neon'])
def test_vertex_deferred_discounts_tokens_and_cache_but_not_search(model):
    base = dict(provider='vertex-ai', model=model, ts='2026-12-05T12:00:00Z',
                input_tokens=1000, output_tokens=150, reasoning_tokens=50,
                cache_read_tokens=200, grounding_queries=2, grounded_prompt=1)
    standard = price_call_from_record(base)
    deferred = price_call_from_record({**base, 'service_tier': 'deferred'})
    assert deferred.status == 'priced'
    assert deferred.token_cost.applied_rate == 'deferred'
    assert deferred.token_cost.cost_usd == standard.token_cost.cost_usd / 2
    assert deferred.retrieval_cost_usd == standard.retrieval_cost_usd == Decimal('.028')
    assert deferred.cost_usd == standard.token_cost.cost_usd / 2 + Decimal('.028')


@pytest.mark.parametrize('extra', [
    {'provider': 'google'}, {'model': 'gemini-2.5-flash'},
    {'batch': True}, {'ts': '2026-12-04T12:00:00Z'},
])
def test_deferred_does_not_guess_unsupported_channel_model_batch_or_history(extra):
    row = dict(provider='vertex-ai', model='gemini-4-argon', ts='2026-12-05T12:00:00Z',
               input_tokens=1000, output_tokens=100, service_tier='deferred')
    result = price_call_from_record({**row, **extra})
    assert result.status != 'priced' and result.cost_usd is None
    if result.token_cost.price is not None:
        assert 'service_tier' in result.missing_dimensions


@pytest.mark.parametrize('policy', [False, {'effective_from': 'bad', 'input_per_mtok': 1, 'output_per_mtok': 2},
    {'effective_from': '2026-12-05', 'input_per_mtok': -1, 'output_per_mtok': 2},
    {'effective_from': '2026-12-05', 'input_per_mtok': 1, 'output_per_mtok': float('nan')},
    {'effective_from': '2026-12-05', 'input_per_mtok': 1}])
@pytest.mark.parametrize('tier', ['deferred', 'priority', 'flex'])
def test_invalid_tier_policy_is_rejected(policy, tier):
    from metergraph_core import CatalogError, load_catalog
    from metergraph_core.loader import parse_catalog
    document = load_catalog().document
    row = next(p for m in document['models'] if m['canonical_id'] == 'google/gemini-4-argon'
               for p in m['prices'] if p['channel'] == 'google-vertex-ai')
    row.setdefault('rules', {})[tier] = policy
    with pytest.raises(CatalogError):
        parse_catalog(document)


def test_deferred_uses_explicit_effective_dated_rates_like_priority():
    from metergraph_core import load_catalog
    document = load_catalog().document
    offering = next(p for m in document['models'] if m['canonical_id'] == 'google/gemini-4-argon'
                    for p in m['prices'] if p['channel'] == 'google-vertex-ai' and 'deferred' in p.get('rules', {}))
    offering['rules']['deferred'] = {'effective_from': '2026-12-05',
        'input_per_mtok': '.123', 'output_per_mtok': '2', 'cache_read_per_mtok': '.01'}
    from metergraph_core.loader import load_catalog_document
    loaded = load_catalog_document(document)
    row = dict(provider='vertex-ai', model='gemini-4-argon', ts='2026-12-05T12:00:00Z',
               input_tokens=1000, output_tokens=100, service_tier='deferred')
    result = price_call_from_record(row, catalog=loaded)
    assert result.status == 'priced' and result.token_cost.applied_rate == 'deferred'
    assert result.token_cost.cost_usd == Decimal('.000323')


@pytest.mark.parametrize('model', ['gemini-4-argon', 'gemini-4-hydrogen'])
@pytest.mark.parametrize('tier,expected', [(None, 'standard'), ('', 'standard'), ('  STANDARD ', 'standard'), ('standard', 'standard'), ('default', 'standard'),
    ('standard_only', 'standard'), ('auto', 'standard'), ('on_demand', 'standard'),
    ('deferred', 'deferred'), ('priority', 'priority'), ('fast', 'priority'), ('FAST', 'priority'), ('Priority', 'priority'), ('batch', 'batch')])
def test_supported_vertex_rate_is_consistent_across_public_entrypoints(model, tier, expected):
    from metergraph_core import ModelUsage, cost_from_response, load_catalog, price_call_from_response
    at = '2026-12-05T12:00:00Z'
    response = {'modelVersion': model, 'usageMetadata': {'promptTokenCount': 1000, 'candidatesTokenCount': 100}}
    loaded = load_catalog()
    direct = loaded.calculate_cost(model=model, provider='vertex-ai', at=at,
        usage=ModelUsage(input_tokens=1000, output_tokens=100, service_tier=tier))
    native = cost_from_response('vertex-ai', response, at=at, service_tier=tier)
    complete = price_call_from_response('vertex-ai', response, at=at, service_tier=tier).token_cost
    record = price_call_from_record(dict(provider='vertex-ai', model=model, ts=at,
        input_tokens=1000, output_tokens=100, service_tier=tier)).token_cost
    for result in (direct, native, complete, record):
        assert result.status == 'priced' and result.applied_rate == expected
        assert result.cost_usd == direct.cost_usd


@pytest.mark.parametrize('tier', ['future-tier', 'deferred'])
def test_unsupported_rate_is_consistent_across_public_entrypoints(tier):
    from metergraph_core import ModelUsage, cost_from_response, load_catalog, price_call_from_response
    at = '2026-12-05T12:00:00Z'
    response = {'object': 'response', 'model': 'gpt-5.4-mini', 'usage': {'input_tokens': 1000, 'output_tokens': 100}}
    loaded = load_catalog()
    results = [loaded.calculate_cost(model='gpt-5.4-mini', provider='openai', at=at,
        usage=ModelUsage(input_tokens=1000, output_tokens=100, service_tier=tier)),
        cost_from_response('openai', response, at=at, service_tier=tier),
        price_call_from_response('openai', response, at=at, service_tier=tier).token_cost,
        price_call_from_record(dict(provider='openai', model='gpt-5.4-mini', ts=at,
            input_tokens=1000, output_tokens=100, service_tier=tier)).token_cost]
    for result in results:
        assert result.status == 'partial'
        assert result.applied_rate is None
        assert 'unsupported_service_tier' in result.reasons
        assert 'service_tier' in result.missing_dimensions
        assert result.cost_usd == results[0].cost_usd
    cached = loaded.calculate_cost(model='gpt-5.4-mini', provider='openai', at=at,
        usage=ModelUsage(input_tokens=1000, output_tokens=100))
    reused = price_call_from_record(dict(provider='openai', model='gpt-5.4-mini', ts=at,
        input_tokens=1000, output_tokens=100, service_tier=tier), token_cost=cached).token_cost
    assert reused.status == 'partial' and reused.applied_rate is None
    assert 'service_tier' in reused.missing_dimensions


def test_applied_rate_contract_is_public():
    from typing import get_args
    from metergraph_core import APPLIED_RATES, AppliedRate
    assert APPLIED_RATES == frozenset(get_args(AppliedRate))
    assert {'standard', 'deferred', 'off_peak'} <= APPLIED_RATES


@pytest.mark.parametrize('provider,model', [
    ('vertex-ai', 'gemini-4-neon'),
    ('vertex-ai', 'projects/example-project/locations/global/publishers/google/models/gemini-4-neon'),
    ('google', 'projects/example-project/locations/global/publishers/google/models/gemini-4-neon'),
])
@pytest.mark.parametrize('tier,tokens', [('standard', '.00468'), ('batch', '.00234'), ('deferred', '.00234')])
def test_vertex_neon_identity_and_tier_prices_include_search(provider, model, tier, tokens):
    result = price_call_from_record(dict(provider=provider, model=model, ts='2026-12-11T12:00:00Z',
        input_tokens=1000, output_tokens=150, reasoning_tokens=50, cache_read_tokens=200,
        grounding_queries=2, service_tier=tier))
    assert result.status == 'priced'
    assert result.token_cost.canonical_model == 'google/gemini-4-neon'
    assert result.token_cost.price.pricing_channel == 'google-vertex-ai'
    assert result.token_cost.applied_rate == tier
    assert result.token_cost.cost_usd == Decimal(tokens)
    assert result.retrieval_cost_usd == Decimal('.028')
    assert result.cost_usd == Decimal(tokens) + Decimal('.028')


@pytest.mark.parametrize('model,standard,discounted', [
    ('gemini-4-carbon', '.006', '.003'),
    ('gemini-3.5-flash-lite', '.00055', '.000275'),
    ('gemini-3.1-flash-lite', '.0004', '.0002'),
    ('gemini-3-flash-preview', '.0008', '.0004'),
    ('gemini-2.5-pro', '.00225', '.001125'),
    ('gemini-2.5-flash', '.00055', '.000275'),
    ('gemini-2.5-flash-lite', '.00014', '.00007'),
])
@pytest.mark.parametrize('native_resource', [False, True])
@pytest.mark.parametrize('tier', ['standard', 'batch'])
def test_vertex_published_text_offerings(model, standard, discounted, native_resource, tier):
    identity = f'projects/example-project/locations/global/publishers/google/models/{model}' if native_resource else model
    result = price_call_from_record(dict(provider='vertex-ai', model=identity,
        ts='2026-12-11T12:00:00Z', input_tokens=1000, output_tokens=100, service_tier=tier))
    assert result.status == 'priced'
    assert result.token_cost.price.pricing_channel == 'google-vertex-ai'
    assert result.cost_usd == Decimal(discounted if tier == 'batch' else standard)


@pytest.mark.parametrize('model', ['gemini-4-carbon', 'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite'])
def test_vertex_new_deferred_offerings_keep_search_at_standard_rate(model):
    row = dict(provider='vertex-ai', model=model, ts='2026-12-11T12:00:00Z',
        input_tokens=1000, output_tokens=100, grounding_queries=2, grounded_prompt=1)
    standard = price_call_from_record(row)
    deferred = price_call_from_record({**row, 'service_tier': 'deferred'})
    assert deferred.status == 'priced'
    assert deferred.token_cost.applied_rate == 'deferred'
    assert deferred.token_cost.cost_usd == standard.token_cost.cost_usd / 2
    assert deferred.retrieval_cost_usd == standard.retrieval_cost_usd == Decimal('.028')


def test_vertex_flash_image_does_not_guess_output_modality_rate():
    result = price_call_from_record(dict(provider='vertex-ai', model='gemini-2.5-flash-image',
        ts='2026-12-11T12:00:00Z', input_tokens=1000, output_tokens=100))
    assert result.status == 'partial'
    assert result.token_cost.price.pricing_channel == 'google-vertex-ai'
    assert result.cost_usd is None
    assert result.token_cost.price.input_per_mtok == Decimal('.3')
    assert 'output_rate_unavailable' in result.token_cost.reasons


def test_vertex_25_pro_long_context_applies_to_standard_and_batch():
    row = dict(provider='vertex-ai', model='gemini-2.5-pro', ts='2026-12-11T12:00:00Z',
        input_tokens=200001, output_tokens=100)
    assert price_call_from_record(row).cost_usd == Decimal('.5015025')
    assert price_call_from_record({**row, 'service_tier': 'batch'}).cost_usd == Decimal('.25075125')


def test_vertex_new_rates_do_not_backdate_unverified_history():
    result = price_call_from_record(dict(provider='vertex-ai', model='gemini-4-carbon',
        ts='2026-12-10T12:00:00Z', input_tokens=1000, output_tokens=100))
    assert result.status == 'unpriced'
