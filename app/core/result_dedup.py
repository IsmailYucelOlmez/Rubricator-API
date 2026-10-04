import re
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

# Multi-book bundles: "Kanıt Peşinde Seti (5 Kitap)", "... (4 Kitap Set)", "Kutulu Set".
_BUNDLE_PATTERN = re.compile(r"\bset(i)?\b|\(\s*\d+\s*kitap|\bkutulu\b")
# Binding/format markers that make two listings of the same book look different.
_EDITION_PATTERN = re.compile(
    r"\((?:ciltli|ciltsiz|cep boy|karton kapak|şömizli|sert kapak|büyük boy|özel baskı)\)"
)
_NON_WORD = re.compile(r"[\W_]+")


def _fold(text: str | None) -> str:
    # Plain str.lower() turns "İ" into "i̇" (i + combining dot), so map Turkish capitals first.
    return (text or "").replace("İ", "i").replace("I", "ı").lower()


def is_bundle(title: str | None) -> bool:
    return bool(_BUNDLE_PATTERN.search(_fold(title)))


def book_key(title: str | None, authors: str | None) -> tuple[str, str]:
    """Normalized (title, first author): equal for re-listings of the same book."""
    folded_title = _EDITION_PATTERN.sub(" ", _fold(title))
    first_author = _fold(authors).split(";")[0]
    return (
        _NON_WORD.sub(" ", folded_title).strip(),
        _NON_WORD.sub(" ", first_author).strip(),
    )


def drop_duplicates_and_bundles(
    items: Sequence[T],
    payload: Callable[[T], dict],
    limit: int,
) -> list[T]:
    """Filter a relevance-ordered candidate list for display.

    Keeps the first (most relevant) listing of each title+author. Bundles are dropped
    unless there are too few other books to reach `limit`; then the best of them
    fill the remaining slots, so a search never comes back shorter because of this.
    """
    seen: set[tuple[str, str]] = set()
    books: list[T] = []
    bundles: list[T] = []
    for item in items:
        data = payload(item)
        key = book_key(data.get("title"), data.get("authors"))
        if key in seen:
            continue
        if any(key):  # rows with no title and no author can't be told apart; keep them
            seen.add(key)
        (bundles if is_bundle(data.get("title")) else books).append(item)

    if len(books) >= limit:
        return books
    return books + bundles[: limit - len(books)]
