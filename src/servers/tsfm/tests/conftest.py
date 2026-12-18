"""Test config — keep the suite hermetic.

Production reads the catalog from CouchDB (the `MODEL_CATALOG_DBNAME` collection, defaulting to
`model_catalog`, loaded by src/couchdb/init_data.py). Tests force the in-memory backend and seed it
from the same shipped seed file, so they need no running service.
"""

import json
import os

import pytest

os.environ["TSFM_STORE"] = "memory"

_SEEDS = os.environ.get("TSFM_SEEDS_DIR") or os.path.normpath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "couchdb", "scenarios_data", "shared", "tsfm",
    )
)



async def call_tool(mcp_instance, name: str, args: dict):
    """Invoke a tool through the MCP boundary and return its payload.

    FastMCP's wire shape is not uniform: a tool annotated `-> Union[X, ErrorResult]` arrives
    wrapped as {"result": {...}}, while one annotated `-> X` (a bare model, e.g. model_template)
    arrives flat. Unwrap the envelope so tests can assert on the payload either way.
    """
    content, _ = await mcp_instance.call_tool(name, args)
    payload = json.loads(content[0].text)
    if isinstance(payload, dict) and set(payload) == {"result"}:
        return payload["result"]
    return payload


def _seed_into(store):
    """Load the shipped model_catalog seed into a store (test-only)."""
    from ..stores import model_store

    for doc in json.load(open(os.path.join(_SEEDS, "model_catalog.json"))):
        doc.setdefault("_id", f"model:{doc['model_id']}")
        store.put(model_store.collection_name(), doc)
    return store


def seeded_store():
    """A MemoryStore preloaded with the shipped model_catalog seed."""
    from ..core import store as store_mod

    return _seed_into(store_mod.make_store())


@pytest.fixture(scope="session", autouse=True)
def _seed_main_store():
    """The tool surface reads the module-level main._STORE; fill it for the hermetic run."""
    from .. import main

    _seed_into(main._STORE)


_FAKE_HF_FORECASTER = "servers.tsfm.tests.fake_hf_forecaster.FakeTTMForecaster"


@pytest.fixture(autouse=True)
def _allow_fake_hf_forecaster(monkeypatch):
    """Let the test-only FakeTTMForecaster through the estimator allowlist.

    resolver._import_target only accepts public sktime/sklearn/pyod classes, so the
    torch-free test double under servers.tsfm.tests is refused and the lifecycle tests
    that register it fail. Allow that one dotted path, still requiring a sktime
    estimator subclass; every other path goes through the real check unchanged.

    Test modules import the server both as ``servers.tsfm`` and, through relative
    imports, as ``src.servers.tsfm``, so each loaded copy of the resolver is patched.
    """
    import importlib
    import sys

    from sktime.base import BaseEstimator

    importlib.import_module("servers.tsfm.substrate.resolver")
    for name in ("servers.tsfm.substrate.resolver", "src.servers.tsfm.substrate.resolver"):
        resolver = sys.modules.get(name)
        if resolver is None:
            continue

        def _import_target(path, _real=resolver._import_target):
            if path == _FAKE_HF_FORECASTER:
                module, cls_name = path.rsplit(".", 1)
                target = getattr(importlib.import_module(module), cls_name)
                assert issubclass(target, BaseEstimator)
                return target
            return _real(path)

        monkeypatch.setattr(resolver, "_import_target", _import_target)
