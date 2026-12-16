"""Project context loading for TBAF."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import SchemaValidationError
from .hashing import compute_code_hash, sha256_file, sha256_json
from .jsonio import read_json
from .validation import validate

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def workspace_root(project_root: Path) -> Path:
    """TBAF lives at ``<workspace>/<task>/TBAF``."""
    return project_root.resolve().parents[1]


@dataclass(frozen=True)
class Context:
    project_root: Path
    workspace_root: Path
    config: dict[str, Any]
    config_sha256: str
    code_hash: dict[str, Any]

    @property
    def evidence_root(self) -> Path:
        return self.project_root / self.config["project"]["evidence_root"]

    @property
    def code_sha256(self) -> str:
        return str(self.code_hash["sha256"])

    def evidence_path(self, module: str, filename: str) -> Path:
        return self.evidence_root / module / filename

    def artifact_path(self, relative: str) -> Path:
        return (self.workspace_root / relative).resolve()

    def project_path(self, relative: str) -> Path:
        return (self.project_root / relative).resolve()

    def load_sealed(self, relative_evidence_path: str) -> dict[str, Any]:
        from .integrity import verify

        path = self.evidence_root / relative_evidence_path
        payload = read_json(path)
        verify(payload)
        return payload

    def record_input(self, relative_evidence_path: str) -> dict[str, str]:
        path = self.evidence_root / relative_evidence_path
        return {"path": relative_evidence_path, "sha256": sha256_file(path)}


def load_config(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve() if project_root is not None else DEFAULT_PROJECT_ROOT
    config = read_json(root / "configs" / "tbaf_config.json")
    schema = read_json(root / "CONFIG_SCHEMA.json")
    errors = validate(config, schema)
    if errors:
        raise SchemaValidationError("config failed schema validation:\n" + "\n".join(errors))
    return config


def load_context(project_root: str | Path | None = None, *, hash_code: bool = True) -> Context:
    root = Path(project_root).resolve() if project_root is not None else DEFAULT_PROJECT_ROOT
    config = load_config(root)
    return Context(
        project_root=root,
        workspace_root=workspace_root(root),
        config=config,
        config_sha256=sha256_json(config),
        code_hash=compute_code_hash(root) if hash_code else {"sha256": "NOT_COMPUTED", "files": []},
    )
