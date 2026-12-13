# Using metergraph-core

`metergraph-core` supplies a model catalog and calculates costs for LLM calls.
For installation and a first example, start with the [Core README](../README.md).
This guide helps you choose an API; the [detailed reference](usage-reference.md)
covers edge cases and complete behavior.

| What you have | Start here |
|---|---|
| Model, provider, time and token counts | [Calculate a cost](#direct-lookup-and-usage-cost) |
| A provider response | [Cost a provider response](#costing-a-provider-response) |
| A response or usage record with retrieval fees | [Price a complete call](#complete-call-pricing) |
| An application serving requests | [Catalog lifecycle](#catalog-lifecycle) |
| Model identities or execution routes | [Model registry](#model-registry) |

## Loading catalogs

```python
from metergraph_core import load_catalog

catalog = load_catalog(region="global")
```

By default, `load_catalog()` loads the bundled catalog. To use a different
catalog, pass a path or set `METERGRAPH_PRICE_CATALOG_PATH`. An explicit path
wins. A configured but invalid path raises an error; it does not silently fall
back. Use `load_catalog_document()` for an already parsed document.

See [catalog loading and versioning](usage-reference.md#loading-catalogs) for
validation, regions and content hashes.

## Catalog lifecycle

For a service, share a `Catalogs` instance and prepare it before accepting
requests. Choose either `start()` for an owned refresh thread or `prepare()`
and `refresh()` when your application schedules refreshes. Request handlers
use `current()`; call `stop()` during shutdown.

The [service examples](../README.md#serving-real-time-requests) show both
options. See the [lifecycle reference](usage-reference.md#catalog-lifecycle)
for custom loaders, concurrency and failure handling.

## Pricing calls

### Direct lookup and usage cost

Use `calculate_cost()` when you have token counts, or `lookup_price()` to
inspect the applicable price without calculating a cost.

```python
from metergraph_core import ModelUsage, load_catalog

catalog = load_catalog(region="global")
result = catalog.calculate_cost(
    model="gpt-5.4-mini",
    provider="openai",
    at="2026-08-17T00:00:00Z",
    usage=ModelUsage(input_tokens=1000, output_tokens=200),
)
print(result.status, result.model_id, result.cost, result.currency)
```

**Check `status` before treating a cost as complete.** `priced` means the
cost was calculated; `partial` retains any known subtotal while identifying
missing information; `unpriced` means the catalog could not price the call.
Missing token counts are unknown, not zero. A last-known price can remain
`priced` after it ends, with `price_ended` in `reasons`.

Specify `channel` when you know where the call was served; it takes precedence
over `provider`. Supply `region` when regional prices differ. Prices are
resolved at the requested time, and the result identifies the catalog model
and price row.

See [pricing details](usage-reference.md#direct-lookup-and-usage-cost) for
cache, batch, region, warnings and effective-date behavior.

### Resolving a model and channel

For planning, `catalog.snapshot.resolve_price(model=..., channel=..., at=...)`
returns the effective catalog price for a specific channel, or `None`. It
never substitutes a different channel's price. See
[model and channel resolution](usage-reference.md#resolving-a-model-and-channel)
for aliases, regions and Bedrock fallback rules.

### Costing a provider response

Use `cost_from_response()` for token-only pricing from a provider SDK response
or equivalent JSON:

```python
from metergraph_core import cost_from_response

# response is an OpenAI SDK response or equivalent JSON.
result = cost_from_response("openai", response)
print(result.status, result.model_id, result.cost, result.currency)
```

Core reads usage and other billing fields, not prompt or output content. The
response creation time determines the price unless you pass `at=`; if no time
is present, Core uses the current time. Supply `channel=` when the serving
channel differs from the provider's direct channel.

See [supported response formats and billing rules](usage-reference.md#costing-a-provider-response).
For token costs plus supported retrieval fees, use the complete-call APIs below.

### Complete call pricing

`price_call_from_response()` combines token costs with supported retrieval
fees. `cost_from_response()` remains token-only. For normalized usage, use
`price_call()`; to combine an existing token result with retrieval charges, use
`compose_call_cost()`.

A complete result sets `cost_usd`; known components and estimates remain
separate when some charges are unknown. See [complete call pricing](usage-reference.md#complete-call-pricing)
for supported operations, result fields and an example.

### Complete costs from captured usage

Use `price_call_from_record(record)` for normalized SDK or relay usage. It
prices supported token and retrieval usage without reading prompt or response
content. Unknown rates, counts or billing dimensions remain partial or
unpriced. See [captured usage pricing](usage-reference.md#complete-costs-from-captured-usage)
for supported evidence, failures and gateway reconciliation.

## Model registry

```python
from metergraph_core import load_model_registry

models = load_model_registry()
for candidate in models.candidates("gateway"):
    print(candidate.id, candidate.display_name, candidate.pricing_channel)
```

The registry holds model identities, executable routes and candidate groups;
the catalog holds prices. A model can be known without having an executable
route. See the [registry reference](usage-reference.md#model-registry) for
release dates and validation.

### Reference execution routes

Use `resolve_reference_route()` to find the name to send to a provider for a
model observed in an earlier call. For example, a call recorded as
`gpt-5.4-mini` on OpenAI can be resolved to a request name on Vercel AI Gateway:

```python
route = catalog.resolve_reference_route(
    model="gpt-5.4-mini", source_channel="openai-api",
    captured_at="2026-11-01T00:00:00Z",
    target_channel="vercel-ai-gateway", executed_at="2026-12-01T00:00:00Z",
)
if route.status == "resolved":
    print(route.canonical_model, route.wire_model)
    # openai/gpt-5.4-mini openai/gpt-5.4-mini
else:
    print(route.status, route.reason)
```

Here `captured_at` is the time of the original call; `executed_at` is the time
of the new call. `wire_model` is the name to send to the target provider.
Provide a source channel only when known. If identity is ambiguous or no
currently priced route exists, Core returns a reason instead of a wire name.
It does not check credentials or make a request. See [reference execution routes](usage-reference.md#reference-execution-routes)
for regional and ended-price behavior.

### Gateway routes from the catalog

Use `catalog_gateway_routes(models, catalog, at=...)` to discover qualifying
Vercel AI Gateway routes from catalog data. See [gateway routes](usage-reference.md#gateway-routes-from-the-catalog)
for eligibility, ordering and training policy.

### Model families

Use `catalog.model_family(canonical_id)` or
`catalog.family_for_model(provider, model)` for display and grouping. Family
metadata does not establish that one model can replace another. See
[model families](usage-reference.md#model-families) for ambiguity and schema rules.

### Training policy

Use `models.effective_training_policy(route_key)` to inspect the recorded
training policy for a route. It reports the policy and its source level; it
does not verify an account's configuration or agreements. See
[training policy](usage-reference.md#training-policy) for values and inheritance.

## Billing evidence

`normalize_gateway_evidence()` and `resolve_billing()` reconcile qualified
gateway-reported charges with catalog estimates. See [billing evidence](usage-reference.md#billing-evidence)
for supported evidence and precedence.

## Model reliability

`classify_model_reliability()` derives availability and refusal outcomes from
structured provider facts. See [model reliability](usage-reference.md#model-reliability)
for supported signals and the meaning of unknown outcomes.

## Package scope

Core owns reusable model and pricing data and deterministic pricing rules.
Hosted ingestion, authentication, databases and dashboards belong to the
applications that use Core. See [package scope](usage-reference.md#package-scope).

## Public API

See the [public API reference](usage-reference.md#public-api) and the package's
exported symbols in [`metergraph_core`](../src/metergraph_core/__init__.py).
