"""Server configuration delegates catalog loading to metergraph-core."""

from metergraph_core import CatalogSnapshot, load_catalog

from metergraph_server.prices import load_identity


def test_server_loader_uses_core_bundled_catalog():
    loaded = load_identity()
    assert loaded.version == load_catalog().version
    assert loaded.document["models"]
    assert isinstance(loaded.snapshot, CatalogSnapshot)
    assert loaded.content_hash == load_catalog().content_hash


def test_server_loader_resolves_environment_and_explicit_overrides(monkeypatch):
    from metergraph_server import prices

    calls = []
    monkeypatch.setattr(prices, "load_catalog", lambda path, *, region: calls.append((path, region)))
    monkeypatch.setenv("MG_PRICES_PATH", "environment.json")
    monkeypatch.setenv("MG_REGION", "eu")
    prices.load_identity()
    prices.load_identity("explicit.json", region="global")
    assert calls == [("environment.json", "eu"), ("explicit.json", "global")]
