"""Settings loaded from .env. Nothing here has a secret as a default."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: str = ""
    # LLM_STUB=1 -> run the agent pipeline offline with canned responses.
    llm_stub: bool = False

    # Local fallback: if a live Claude call raises for any reason (bad key,
    # rate limit, network, retired model...), retry the same call against a
    # local Ollama model instead of failing the turn. Requires `ollama serve`
    # running with these models pulled. Set to 0 to let Claude errors raise.
    local_fallback_enabled: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_router_model: str = "qwen2.5:1.5b"
    ollama_analyst_model: str = "qwen2.5:3b-instruct"

    # EDGAR blocks requests whose User-Agent lacks a contact email.
    edgar_user_agent: str = ""

    auth_email: str = ""
    auth_password_hash: str = ""
    jwt_secret: str = ""
    jwt_access_ttl_minutes: int = 15
    jwt_refresh_ttl_days: int = 14

    host: str = "127.0.0.1"
    port: int = 8000
    cors_origin: str = "http://localhost:4200"

    duckdb_path: Path = ROOT / "data" / "facts.duckdb"
    chroma_path: Path = ROOT / "data" / "chroma"
    edgar_cache: Path = ROOT / "data" / "edgar_cache"
    companies_dir: Path = ROOT / "data" / "companies"

    # Logging: a rotating file handler writes here (see logging_setup.py).
    logs_dir: Path = ROOT / "logs"
    log_file_name: str = "stock-macro-analysis-crewai.log"
    log_level: str = "INFO"

    def require(self, *names: str) -> None:
        """Fail loudly at startup rather than mysteriously at first use."""
        missing = [n for n in names if not getattr(self, n)]
        if missing:
            raise RuntimeError(
                f"Missing required settings: {', '.join(missing)}. "
                f"Copy .env.example to .env and fill them in."
            )


settings = Settings()
