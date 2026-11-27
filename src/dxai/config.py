from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="DXAI_", extra="ignore")

    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    reports_dir: Path = ROOT / "reports"

    dataset_url: str = (
        "https://huggingface.co/datasets/miminmoons/"
        "olist-ecommerce-for-delivery-and-review-prediction/resolve/main/data"
    )

    transformer_model: str = "neuralmind/bert-base-portuguese-cased"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    retrieval_k: int = 8
    seed: int = 42

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()
