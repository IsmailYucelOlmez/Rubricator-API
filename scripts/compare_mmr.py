"""Compare catalog search with and without MMR for a fixed set of descriptions.

Each description is embedded once; the same query vector is then searched twice:
- MMR off (lambda=1.0): Qdrant returns the top `limit` hits directly, no 50-book pool.
- MMR on (settings.search_mmr_lambda): `initial_top_k` candidates diversified down to `limit`.

Usage: python -m scripts.compare_mmr [--language tr|en|none] [--limit 16] [--out docs/MMR_KARSILASTIRMA.md]
"""
import argparse
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from app.core.config import ROOT_DIR, settings
from app.data.datasources.gemini import GeminiEmbeddingClient
from app.data.repositories.qdrant_book_catalog_repository import QdrantBookCatalogRepository

DESCRIPTIONS = [
    "Savaş sonrası yıkılmış bir şehirde hayatta kalmaya çalışan bir ailenin hikayesi",
    "Gizemli bir cinayeti çözmeye çalışan zeki bir dedektifin anlatıldığı polisiye roman",
    "Yapay zeka ve insanlığın geleceğini sorgulayan bilim kurgu",
    "Osmanlı döneminde geçen, aşk ve entrika dolu tarihi roman",
    "Kişisel gelişim, alışkanlıklar ve motivasyon üzerine pratik bir kitap",
]


def _search(repo, vector, limit, language, mmr_lambda):
    previous = settings.search_mmr_lambda
    settings.search_mmr_lambda = mmr_lambda
    try:
        return repo.search_by_embedding(vector, None, limit, settings.initial_top_k, language)
    finally:
        settings.search_mmr_lambda = previous


def _mean_pairwise_similarity(repo, rows) -> float | None:
    """Average cosine similarity between result books (lower = more diverse)."""
    isbns = [str(row["isbn13"]) for row in rows if row.get("isbn13")]
    vectors = repo.get_vectors(isbns)
    matrix = np.asarray([vectors[isbn] for isbn in isbns if isbn in vectors], dtype=np.float32)
    if len(matrix) < 2:
        return None
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    sims = [float(matrix[i] @ matrix[j]) for i, j in combinations(range(len(matrix)), 2)]
    return sum(sims) / len(sims)


def _cell(text) -> str:
    return str(text or "").replace("|", "/").replace("\n", " ").strip()


def _book_table(rows, other_isbns) -> list[str]:
    lines = ["| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |", "|---|---|---|---|---|---|"]
    for index, row in enumerate(rows, 1):
        authors = _cell(row.get("authors")).split(";")[0]
        shared = "✓" if row.get("isbn13") in other_isbns else "—"
        lines.append(
            f"| {index} | {_cell(row.get('title'))} | {authors} | {_cell(row.get('simple_category'))} "
            f"| {row['similarity']:.3f} | {shared} |"
        )
    return lines


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", default="tr", help="tr, en or none (whole catalog)")
    parser.add_argument("--limit", type=int, default=settings.default_limit)
    parser.add_argument("--lambda", dest="mmr_lambda", type=float, default=settings.search_mmr_lambda)
    parser.add_argument("--out", default="docs/MMR_KARSILASTIRMA.md")
    args = parser.parse_args()
    language = None if args.language == "none" else args.language

    embeddings = GeminiEmbeddingClient()
    repo = QdrantBookCatalogRepository(embeddings)

    report = [
        "# MMR Karşılaştırma Raporu",
        "",
        f"Tarih: {date.today().isoformat()} · Koleksiyon: `{settings.qdrant_collection}` · "
        f"Dil filtresi: `{language or 'yok'}` · limit: {args.limit}",
        "",
        f"- **MMR kapalı:** λ=1.0, Qdrant'tan doğrudan ilk {args.limit} sonuç (50'lik havuz yok).",
        f"- **MMR açık:** λ={args.mmr_lambda}, {settings.initial_top_k} aday çekilip MMR ile "
        f"{args.limit} kitaba indirgeniyor.",
        "- Her açıklama bir kez embed edilir; iki arama aynı sorgu vektörünü kullanır.",
        "- *Ort. ikili benzerlik*: sonuç kitaplarının birbirine ortalama kosinüs benzerliği "
        "(düşük = daha çeşitli). *Ort. alaka*: sorguya ortalama benzerlik.",
        "",
    ]
    summary = [
        "## Özet",
        "",
        "| # | Açıklama | Ortak kitap | Ort. alaka (kapalı → açık) | Ort. ikili benzerlik (kapalı → açık) |",
        "|---|---|---|---|---|",
    ]
    details: list[str] = []

    for number, description in enumerate(DESCRIPTIONS, 1):
        print(f"[{number}/{len(DESCRIPTIONS)}] {description}")
        vector = embeddings.embed_query(description)
        if vector is None:
            raise RuntimeError(f"Embedding failed for: {description}")

        plain = _search(repo, vector, args.limit, language, 1.0)
        diverse = _search(repo, vector, args.limit, language, args.mmr_lambda)
        plain_isbns = {row["isbn13"] for row in plain}
        diverse_isbns = {row["isbn13"] for row in diverse}
        shared = len(plain_isbns & diverse_isbns)

        rel_plain = sum(r["similarity"] for r in plain) / len(plain) if plain else None
        rel_diverse = sum(r["similarity"] for r in diverse) / len(diverse) if diverse else None
        pair_plain = _mean_pairwise_similarity(repo, plain)
        pair_diverse = _mean_pairwise_similarity(repo, diverse)

        summary.append(
            f"| {number} | {description} | {shared}/{args.limit} "
            f"| {_fmt(rel_plain)} → {_fmt(rel_diverse)} | {_fmt(pair_plain)} → {_fmt(pair_diverse)} |"
        )
        details += [
            f"## {number}. {description}",
            "",
            f"Ortak kitap: **{shared}/{args.limit}** · MMR'nin çıkardığı: {len(plain_isbns - diverse_isbns)} · "
            f"MMR'nin eklediği: {len(diverse_isbns - plain_isbns)}",
            "",
            "### MMR kapalı (ilk sonuçlar)",
            "",
            *_book_table(plain, diverse_isbns),
            "",
            f"### MMR açık (λ={args.mmr_lambda})",
            "",
            *_book_table(diverse, plain_isbns),
            "",
        ]

    out = ROOT_DIR / args.out
    out.write_text("\n".join(report + summary + [""] + details), encoding="utf-8")
    print(f"Report written to {Path(args.out)}")


if __name__ == "__main__":
    main()
