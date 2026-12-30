# metergraph-server

`metergraph-server` is the FastAPI and PostgreSQL backend for the
[open-source Metergraph stack](https://github.com/metergraph/metergraph). It
ingests LLM usage metadata, prices calls with `metergraph-core`, and powers the
self-hosted cost dashboard.

The server is content-blind by construction. Prompts, completions, tool
arguments, and tool results are discarded at ingest and cannot reach the
database. See the repository's [privacy model](https://github.com/metergraph/metergraph/blob/main/docs/privacy.md)
for the exact fields it stores.

For the supported deployment, run the complete stack with Docker Compose as
described in the [self-hosting guide](https://github.com/metergraph/metergraph/blob/main/docs/self-hosting.md).

## Upgrading to 0.2.0

The `metergraph_server.catalog` compatibility module has been removed. Import catalog
types (`Alias`, `CatalogSnapshot`, `CostResult`, `Price`) directly from
`metergraph_core`. Replace `metergraph_server.prices.PricesError` and `parse`
with `metergraph_core.CatalogError` and `parse_catalog`.

Replace `version, document, snapshot = metergraph_server.prices.load(...)` with
`loaded = prices.load_identity(...)`, then use `loaded.version`,
`loaded.document`, and `loaded.snapshot`. `load_identity` continues to resolve
the server's `MG_PRICES_PATH` and `MG_REGION`; explicit arguments take precedence.
`metergraph_core.load_catalog` does not read server environment variables.
