"""Central configuration for Sentinel.

Everything is overridable via environment variables (prefix ``SENTINEL_``)
or a local ``.env`` file. The system is designed to run end-to-end with
zero configuration: no API keys are required for the deterministic
narrative engine.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CORPUS_DIR = REPO_ROOT / "sentinel" / "rag" / "corpus"
FRONTEND_DIR = REPO_ROOT / "frontend"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_", env_file=".env", extra="ignore"
    )

    # --- LLM (optional) ---------------------------------------------------
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""

    # --- Data generation ---------------------------------------------------
    seed: int = 42
    n_accounts: int = 420
    n_days: int = 30

    # --- Detection ----------------------------------------------------------
    alert_score_threshold: float = 0.75
    max_alerts: int = 60
    # Noisy-OR fusion: combined = 1 - (1 - tabular) * (1 - w * graph).
    # The graph layer can only ADD risk, never mask a tabular signal.
    graph_fusion_weight: float = 0.6
    # Analyst capacity for recall@budget metrics (fraction of transactions).
    alert_budget_rate: float = 0.01

    # --- Agent --------------------------------------------------------------
    max_critic_retries: int = 2
    rag_top_k: int = 4

    # --- Server ---------------------------------------------------------------
    port: int = 8000

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)


settings = Settings()
