from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Įkeliame .env
load_dotenv(override=True)


class Settings(BaseModel):
    # Bendra
    OPENAI_API_KEY: Optional[str] = Field(default=os.getenv("OPENAI_API_KEY"))
    EMBEDDING_MODEL: str = Field(default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    CHROMA_DIR: str = Field(default=os.getenv("CHROMA_DIR", "./data/chroma"))
    DOC_DIR: str = Field(default=os.getenv("DOC_DIR", "./data/raw"))
    COLLECTION_NAME: str = Field(default=os.getenv("COLLECTION_NAME", "docs_default"))
    TOP_K: int = Field(default=int(os.getenv("TOP_K", "5")))
    CHUNK_SIZE: int = Field(default=int(os.getenv("CHUNK_SIZE", "800")))
    CHUNK_OVERLAP: int = Field(default=int(os.getenv("CHUNK_OVERLAP", "120")))

    @property
    def chroma_path(self) -> Path:
        return Path(self.CHROMA_DIR).resolve()

    @property
    def docs_path(self) -> Path:
        return Path(self.DOC_DIR).resolve()

    def ensure_dirs(self) -> None:
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.docs_path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
