import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import yaml

import metergraph_core
from metergraph_core import CATALOG_PATH_ENV, CatalogError, Catalogs, load_catalog
from metergraph_core import loader
from metergraph_core.loader import DEFAULT_CATALOG_PATH


def _catalog_file(tmp_path, version="2026-11-01"):
    document = {
        "version": version,
        "currency": "USD",
        "pricing_verified_at": "2026-11-01",
        "models": [{
            "canonical_id": "example/frozen-model",
            "publisher": "example",
            "aliases": [{
                "provider": "vercel",
                "alias": "example/frozen-model",
                "channel": "vercel-ai-gateway",
            }],
            "prices": [{
                "channel": "vercel-ai-gateway",
                "region": "global",
                "effective_from": "2026-10-01",
                "input_per_mtok": 1.0,
                "output_per_mtok": 4.0,
                "source_url": "https://example.com/pricing",
            }],
        }],
    }
    path = tmp_path / "frozen-prices.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_the_variable_name_is_public():
    assert CATALOG_PATH_ENV == "METERGRAPH_PRICE_CATALOG_PATH"
    assert "CATALOG_PATH_ENV" in metergraph_core.__all__


def test_without_the_variable_the_bundled_catalog_loads(monkeypatch):
    monkeypatch.delenv(CATALOG_PATH_ENV, raising=False)
    catalog = load_catalog()

    assert catalog.content_hash == hashlib.sha256(
        DEFAULT_CATALOG_PATH.read_bytes()
    ).hexdigest()


def test_the_variable_names_the_catalog_loaded_without_a_path(monkeypatch, tmp_path):
    path = _catalog_file(tmp_path, version="2026-11-01.2")
    monkeypatch.setenv(CATALOG_PATH_ENV, str(path))
    catalog = load_catalog()

    assert catalog.version == "2026-11-01.2"
    assert catalog.content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    resolved = catalog.snapshot.resolve_price(
        model="example/frozen-model", channel="vercel-ai-gateway",
        at=datetime(2026, 11, 15, tzinfo=timezone.utc),
    )
    assert resolved is not None and resolved.canonical_model == "example/frozen-model"
    # The refreshing holder's default loader reads the same file.
    assert Catalogs().current().version == "2026-11-01.2"


def test_an_explicit_path_wins_over_the_variable(monkeypatch, tmp_path):
    monkeypatch.setenv(CATALOG_PATH_ENV, str(tmp_path / "absent.yaml"))
    assert load_catalog(DEFAULT_CATALOG_PATH).content_hash == hashlib.sha256(
        DEFAULT_CATALOG_PATH.read_bytes()
    ).hexdigest()
    path = _catalog_file(tmp_path)
    assert load_catalog(path).version == "2026-11-01"


@pytest.mark.parametrize(
    "write",
    [
        None,
        "models: [unclosed",
        "version: '2026-11-01'\nmodels: not-a-list\n",
        "- just\n- a\n- list\n",
    ],
    ids=["missing", "malformed-yaml", "invalid-document", "not-a-mapping"],
)
def test_an_unusable_override_fails_without_falling_back(monkeypatch, tmp_path, write):
    path = tmp_path / "override.yaml"
    if write is not None:
        path.write_text(write)
    monkeypatch.setenv(CATALOG_PATH_ENV, str(path))

    with pytest.raises(CatalogError, match=CATALOG_PATH_ENV):
        load_catalog()


_HEADER = "version: '2026-11-01'\ncurrency: USD\npricing_verified_at: '2026-11-01'\n"


@pytest.mark.parametrize(
    "content",
    [
        _HEADER + "models: [null]\n",
        _HEADER + "models:\n  - {canonical_id: example/a, aliases: [null]}\n",
        _HEADER + "models:\n  - {canonical_id: example/a, prices: [null]}\n",
        _HEADER + "models:\n  - {canonical_id: example/a, aliases: not-a-list}\n",
        _HEADER + "models:\n  - {canonical_id: example/a, prices: {channel: x}}\n",
    ],
    ids=["null-model", "null-alias", "null-price", "alias-string", "price-mapping"],
)
def test_malformed_model_shapes_fail_as_catalog_errors(monkeypatch, tmp_path, content):
    path = tmp_path / "override.yaml"
    path.write_text(content)
    monkeypatch.setenv(CATALOG_PATH_ENV, str(path))

    with pytest.raises(CatalogError, match=rf"^{CATALOG_PATH_ENV} names .*must be a"):
        load_catalog()


def test_bytes_that_do_not_decode_fail_as_a_catalog_error(monkeypatch, tmp_path):
    path = tmp_path / "override.yaml"
    path.write_bytes(_HEADER.encode() + b"models: [\xff\xfe\xfd]\n")
    monkeypatch.setenv(CATALOG_PATH_ENV, str(path))

    with pytest.raises(CatalogError, match=CATALOG_PATH_ENV):
        load_catalog()


def test_a_path_with_an_embedded_nul_fails_as_a_catalog_error(monkeypatch):
    # The OS refuses a NUL in a real environment variable, so only the
    # loader's view of the environment is replaced.
    monkeypatch.setattr(
        loader, "os", SimpleNamespace(environ={CATALOG_PATH_ENV: "frozen\x00prices.yaml"})
    )

    with pytest.raises(CatalogError, match=CATALOG_PATH_ENV):
        load_catalog()


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_override_fails(monkeypatch, value):
    monkeypatch.setenv(CATALOG_PATH_ENV, value)
    with pytest.raises(CatalogError, match="blank"):
        load_catalog()
