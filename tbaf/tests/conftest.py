"""Shared pytest fixtures for TBAF.

Fixtures load the real project configuration and real corpus. Adapters are
fitted on the declared training split only, exactly as the pipeline does.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from tbaf_common.context import load_context  # noqa: E402
from tbaf_common.documents import documents_for_split  # noqa: E402
from tbaf_common.jsonio import read_json  # noqa: E402
from tokenizer_adapters.registry import load_adapter  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def ctx():
    return load_context(PROJECT_ROOT, hash_code=False)


@pytest.fixture(scope="session")
def definitions(ctx) -> dict[str, dict]:
    return {definition["arm_id"]: definition for definition in ctx.config["arms"]}


@pytest.fixture(scope="session")
def train_documents(ctx) -> list[str]:
    return documents_for_split(ctx, ctx.config["fitting"]["split"])


@pytest.fixture(scope="session")
def test_documents(ctx) -> list[str]:
    return documents_for_split(ctx, "test")


def _loaded_adapter(ctx, definition, documents):
    adapter = load_adapter(ctx, definition)
    adapter.load()
    adapter.fit(documents)
    return adapter


@pytest.fixture(scope="session")
def bpe_adapter(ctx, definitions, train_documents):
    adapter = _loaded_adapter(ctx, definitions["bpe_reference"], train_documents)
    yield adapter
    adapter.close()


@pytest.fixture(scope="session")
def char_adapter(ctx, definitions, train_documents):
    adapter = _loaded_adapter(ctx, definitions["char_reference"], train_documents)
    yield adapter
    adapter.close()


@pytest.fixture(scope="session")
def aww_adapter(ctx, definitions, train_documents):
    adapter = _loaded_adapter(ctx, definitions["aww_candidate"], train_documents)
    yield adapter
    adapter.close()


@pytest.fixture(scope="session")
def evidence_root(ctx) -> Path:
    return ctx.evidence_root


def load_evidence(ctx, relative: str) -> dict:
    return read_json(ctx.evidence_root / relative)


@pytest.fixture(scope="session")
def evidence(ctx) -> dict[str, dict]:
    return {
        "corpus": load_evidence(ctx, "corpus/corpus_manifest.json"),
        "identity": load_evidence(ctx, "tokenizer_identity/tokenizer_identity.json"),
        "intrinsic": load_evidence(ctx, "intrinsic/tokenizer_quality.json"),
        "performance": load_evidence(ctx, "performance/performance_raw.json"),
        "robustness": load_evidence(ctx, "robustness/robustness.json"),
        "charts": load_evidence(ctx, "charts/chart_manifest.json"),
        "report": load_evidence(ctx, "reports/report_manifest.json"),
        "lock": load_evidence(ctx, "preregistration_lock.json"),
    }
