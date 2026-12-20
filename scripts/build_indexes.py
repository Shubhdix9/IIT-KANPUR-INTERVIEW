"""Build and persist Sparse (BM25) and Dense (BGE-small) indexes over all 244 corpus records."""

from __future__ import annotations

from src.core.config import CORPUS_PATH
from src.retrieval.search_engine import INDEX_DIR, LegalSearchEngine


def main() -> None:
    engine = LegalSearchEngine.build_and_save(corpus_path=CORPUS_PATH, index_dir=INDEX_DIR)
    print("Index build complete:", engine.meta)


if __name__ == "__main__":
    main()
