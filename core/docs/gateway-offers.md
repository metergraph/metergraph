# Gateway offer projection

`project_gateway_offers(registry, catalog, gateway_models, *, at)` makes every
model that both the pricing catalog and a supplied AI Gateway model list carry
available for analysis, without a registry entry or a release per model.

It is pure: it reads only its arguments, performs no network or file I/O, and
never changes them. The caller supplies the Gateway list (the parsed
`https://ai-gateway.vercel.sh/v1/models` document, or its `data` list) and
decides how often to refresh it.

## Result

`GatewayProjection` holds:

- `registry`: the base registry plus one ordinary `vercel` route for each
  newly offered Gateway model, keyed `default:<gateway id>` with id and
  `model_id` equal to the Gateway id, on `vercel-ai-gateway`, in the `default`
  execution profile. Its `gateway` offer group is the base group followed by
  every other offered route, static or projected. Every base model, route,
  profile entry and offer group stays, in its order, so anything derived from
  the base registry, such as recommendations and default selection, is
  unchanged. The base registry object is never modified; callers opt in by
  using the projection's registry.
- `offers`: the availability answer. Use it, not `registry.candidates()`,
  to decide what is available: the registry keeps every base route, including
  static Gateway routes the list no longer carries. These are the Gateway
  routes offered at `at`, static or projected, each with
  the Gateway id, the canonical model, the resolved catalog price (its row,
  rules and source) and the Gateway's public `name`, `owned_by` and `released`.
- `exclusions`: every Gateway entry not offered, and every static `vercel`
  route the list does not carry, each with a reason.
- the catalog version and content hash, the base registry version and `at`, as
  provenance.

## Rules

A Gateway entry is offered when all of these hold:

1. It is the only entry with its id, and its `type` is `language`. When it
   declares `modalities.output`, that JSON array of strings includes `text`.
   An older entry that declares no output modalities is decided by its `type`
   alone, as the Gateway price extractor does; any other declaration, such as
   an object or a string, is unreadable and not offered.
2. The catalog resolves the exact id on `vercel-ai-gateway` at `at` through
   `CatalogSnapshot.resolve_price`, the same channel-exact, effective-dated
   resolution used for pricing. Aliases under any provider count, including a
   publisher's alias on the Gateway channel. The resolved model must spell the
   id as one of its Gateway-channel aliases, as `validate_model_registry`
   requires of a route.
3. The resolved price is in effect at `at`, not a last known price that has
   ended. Its rules, including conditional ones, are carried as resolved; no
   rate is read from the Gateway list.
4. The catalog classes the model `generative`.
5. When a static `vercel` route already uses the id, it is reused and wins. It
   must name the same canonical model and be in the `default` execution
   profile. It is offered whether or not the base `gateway` offer group lists
   it: base membership is curation for recommendations, not a deny list. A
   workspace's explicit policy is applied by the service, not here.

A projected route attaches to the base model when the registry already has it,
keeping its display name, release date, class and training-policy overrides.
Otherwise a model is added with the Gateway `name` (else the canonical id), the
catalog's canonical id and publisher (its id prefix, as the registry requires;
the Gateway's `owned_by` is kept as provenance only), and the Gateway
`released` date. Projected routes carry no training policy of their own, so
they inherit the model override, then the `vercel` provider default, exactly as
static routes do. A policy is never inferred from the publisher.

## Exclusion reasons

| Reason | Meaning |
| --- | --- |
| `invalid_entry` | The Gateway entry is not an object with a nonblank string id, its `modalities` is not an object, or its `modalities.output` is not an array of strings. |
| `not_language` | The Gateway `type` is not `language`. |
| `not_text_output` | The entry declares output modalities without `text`. |
| `ambiguous_identity` | The id appears more than once in the list, resolves to a model that does not spell it, conflicts with a static route of another model or outside the `default` profile, or its projected key or id is already taken. |
| `not_in_catalog` | No catalog model spells the id on `vercel-ai-gateway`. |
| `no_effective_price` | The catalog knows the id on the channel but has no price or alias in effect at `at`, or only an ended one. |
| `not_generative` | The catalog classes the model other than `generative`. |
| `not_in_gateway` | A static `vercel` route whose id the Gateway list does not carry. It stays in the registry. |

## Pinning the catalog a run uses

A process that loads the catalog with `load_catalog()` and no path reads the
file named by `METERGRAPH_PRICE_CATALOG_PATH` (`CATALOG_PATH_ENV`) when it is
set. A service that projected offers from a reviewed catalog can write that
same document to a run-local file and set the variable for the run, so the
run prices exactly the models it was offered. An explicit path wins; a set
variable that is blank or names a missing or invalid file fails with
`CatalogError` rather than falling back to the bundled catalog. The file is a
normal prices document, validated and priced exactly as any other.

## Ownership

Core owns this projection. The service that uses it owns fetching and caching
the Gateway list, when to refresh it, workspace policy and credential checks,
and presentation. Recommendation and default selection read the base registry
and are unchanged.

## Verification

Synthetic tests cover projection, exclusions, inherited policy, unchanged base
selection, and catalog-file validation and precedence. The public package's
artifact check verifies the wheel and source distribution in isolation.

Catalog updates use the existing reviewed pricing workflow. Discovery never
copies Gateway prices directly into the catalog.
