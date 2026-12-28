"""Load ``configs/voyager.local.yaml`` and export it to the environment.

API keys are referenced by environment variable name (``api_key_env``) and
read from the process environment or ``configs/.env`` (gitignored); a literal
``api_key`` is still accepted. Nothing here prints secret values.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "voyager.local.yaml"
EXAMPLE_PATH = ROOT / "configs" / "voyager.local.yaml.example"
DOTENV_PATH = ROOT / "configs" / ".env"
AGENT_ROLES = ("action", "curriculum", "curriculum_qa", "critic", "skill", "planner", "coach")
JEV_DEFAULT_MODEL = "decision-model"


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines (``#`` comments, optional quotes)."""
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def _resolve_key(section: dict, dotenv: dict[str, str]) -> str:
    """Return the section's API key from ``api_key_env`` or a literal ``api_key``."""
    if var := section.get("api_key_env"):
        return os.environ.get(var) or dotenv.get(var, "")
    return str(section.get("api_key") or "")


@dataclass(frozen=True)
class VoyagerConfig:
    """Validated settings from the local config file.

    Attributes:
        mc_port: Minecraft server port.
        base_url: OpenAI-compatible chat endpoint (empty for official OpenAI).
        api_key: Chat API key (never print it).
        models: Chat model id per Voyager agent role.
        embedding_model: Embedding model id.
        embedding_batch_size: Max texts per embedding request.
        max_iterations: Smoke-run iteration budget.
        server_port: Local port of Voyager's mineflayer bridge.
        jev_model: Decision-model id used by the Jev selector.
        jev_base_url: OpenAI-compatible base the ``/systemone`` path hangs off.
        jev_api_key: Key for the decision endpoint (never print it).
        raw: The parsed YAML (contains secrets; never print it).
    """

    mc_port: int
    base_url: str
    api_key: str = field(repr=False)
    models: dict[str, str]
    embedding_model: str
    embedding_batch_size: int
    max_iterations: int
    server_port: int
    jev_model: str
    jev_base_url: str
    jev_api_key: str = field(repr=False)
    raw: dict = field(repr=False)

    @property
    def jev_url(self) -> str:
        """Full decision-model endpoint (``<base_url>/systemone``)."""
        return f"{self.jev_base_url.rstrip('/')}/systemone"

    def describe(self) -> str:
        """Human-readable, secret-free summary."""
        lines = [f"base_url: {self.base_url or '(OpenAI default)'}"]
        lines += [f"{role}_model: {model}" for role, model in self.models.items()]
        lines.append(f"embedding: {self.embedding_model} (batch {self.embedding_batch_size})")
        lines.append(f"jev: {self.jev_model} @ {self.jev_url}")
        return "\n".join(lines)


def load_config(path: Path | None = None) -> VoyagerConfig:
    """Read, validate and export a local config.

    Sets ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` for the chat models and
    ``VOYAGER_EMBEDDING_*`` for ``voyager.llm_compat.OpenAIEmbeddings``.

    Args:
        path: Config YAML to load; defaults to ``configs/voyager.local.yaml``.
            Paper campaigns pass a frozen per-model config so switching models
            never requires editing the shared file.

    Returns:
        Validated config.

    Raises:
        SystemExit: If the file is missing or required fields are unset.
    """
    config_path = path if path is not None else CONFIG_PATH
    if not config_path.is_file():
        sys.exit(f"Missing {config_path}\nCopy {EXAMPLE_PATH.name} to voyager.local.yaml and fill it in.")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    chat = raw.get("openai") or {}
    emb = raw.get("embedding") or {}
    jev = raw.get("jev") or {}
    smoke = raw.get("smoke") or {}

    dotenv = _read_dotenv(DOTENV_PATH)
    api_key = _resolve_key(chat, dotenv)
    if not api_key or api_key.startswith("YOUR_"):
        where = f"{chat['api_key_env']} in {DOTENV_PATH}" if chat.get("api_key_env") else "openai.api_key"
        sys.exit(f"API key not found: set {where}")
    default_model = str(chat.get("model") or "").strip()
    models = {
        r: str(chat.get(f"{r}_model") or default_model).strip() for r in AGENT_ROLES
    }
    missing = [r for r, m in models.items() if not m]
    if missing:
        sys.exit(
            f"Edit {config_path}: set openai.model, or per-role "
            f"openai.{{{', '.join(f'{r}_model' for r in missing)}}}"
        )
    if not emb.get("model"):
        sys.exit(f"Edit {config_path}: set embedding.model (see {EXAMPLE_PATH.name})")

    base_url = str(chat.get("base_url") or "").strip()
    # The decision API only exists on a workspace gateway, so a bare OpenAI base will not do.
    jev_base = str(jev.get("base_url") or base_url).strip()
    if not jev_base:
        sys.exit(f"Edit {CONFIG_PATH}: set jev.base_url (workspace gateway, see {EXAMPLE_PATH.name})")
    cfg = VoyagerConfig(
        mc_port=int(raw.get("mc_port", 25565)),
        base_url=base_url,
        api_key=api_key,
        models=models,
        embedding_model=str(emb["model"]),
        embedding_batch_size=int(emb.get("batch_size", 10)),
        max_iterations=int(smoke.get("max_iterations", 5)),
        server_port=int(smoke.get("server_port", 3000)),
        jev_model=str(jev.get("model") or JEV_DEFAULT_MODEL).strip(),
        jev_base_url=jev_base,
        jev_api_key=_resolve_key(jev, dotenv) or api_key,
        raw=raw,
    )

    os.environ["OPENAI_API_KEY"] = api_key
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_API_BASE"] = base_url
    os.environ["VOYAGER_EMBEDDING_MODEL"] = cfg.embedding_model
    os.environ["VOYAGER_EMBEDDING_API_KEY"] = _resolve_key(emb, dotenv) or api_key
    emb_base = str(emb.get("base_url") or base_url).strip()
    if emb_base:
        os.environ["VOYAGER_EMBEDDING_BASE_URL"] = emb_base
    os.environ["VOYAGER_EMBEDDING_BATCH_SIZE"] = str(cfg.embedding_batch_size)
    return cfg
