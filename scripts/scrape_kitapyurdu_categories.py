"""
Scrape the "İlgili Kategoriler" paths (e.g. "Kitap > Edebiyat > Polisiye") from
Kitapyurdu product pages, using the same raw export CSV as
scrape_kitapyurdu_descriptions.py (it carries each book's product page link).

Kitapyurdu's on-site search does not match ISBNs, so the export's links are the
only reliable way to reach a book's page.

Usage:
  python scripts/scrape_kitapyurdu_categories.py --csv "books.csv" \
      --only-isbns data/merged_tr_books.csv --out data/kitapyurdu_categories.csv --use-curl --resume
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.append(str(_root))

from scripts.scrape_kitapyurdu_descriptions import (  # noqa: E402
    build_session,
    fetch_via_curl,
    load_isbn_set,
    load_rows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_FIELDS = ["isbn13", "category_paths", "category_ids"]
FAILED_FIELDS = ["isbn13", "link", "reason"]
# A book can sit in several categories; paths are joined with this separator.
PATH_SEPARATOR = " | "
_CATEGORY_ID = re.compile(r"/(\d+)\.html")


def extract_categories(html: str) -> list[tuple[str, str]]:
    """(path, category id) pairs from the product page's related-categories block."""
    soup = BeautifulSoup(html, "html.parser")
    categories: list[tuple[str, str]] = []
    for link in soup.select("a.ky-pd-attributes__category-link"):
        path = " > ".join(
            item.get_text(strip=True) for item in link.select(".ky-pd-attributes__category-item")
        )
        match = _CATEGORY_ID.search(link.get("href") or "")
        if path and (path, match.group(1) if match else "") not in categories:
            categories.append((path, match.group(1) if match else ""))
    return categories


def scrape_one(session: requests.Session, row: dict[str, str], timeout: float, use_curl: bool) -> dict[str, Any]:
    isbn = row["isbn"].strip()
    # The export's links end in "&path=1", which is not part of the product URL.
    link = row["link"].strip().split("&", 1)[0]
    try:
        if use_curl:
            html = fetch_via_curl(link, timeout)
        else:
            response = session.get(link, timeout=timeout)
            response.raise_for_status()
            html = response.text
    except Exception as error:
        return {"ok": False, "isbn13": isbn, "link": link, "reason": str(error)[:200]}

    categories = extract_categories(html)
    if not categories:
        return {"ok": False, "isbn13": isbn, "link": link, "reason": "no categories found on page"}
    return {
        "ok": True,
        "isbn13": isbn,
        "category_paths": PATH_SEPARATOR.join(path for path, _ in categories),
        "category_ids": PATH_SEPARATOR.join(cid for _, cid in categories),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape category paths from Kitapyurdu product pages")
    parser.add_argument("--csv", required=True, type=Path, help="Raw Kitapyurdu export CSV (isbn, link columns)")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV (appended to if it exists)")
    parser.add_argument("--failed-out", type=Path, default=None)
    parser.add_argument("--only-isbns", type=Path, default=None, help="Only scrape ISBNs present here (isbn13 col)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--delay", type=float, default=0.5, help="Per-request delay (seconds) to self-throttle")
    parser.add_argument("--limit", type=int, default=None, help="Cap number of rows processed")
    parser.add_argument("--sample", action="store_true", help="With --limit: take an evenly spread sample")
    parser.add_argument("--resume", action="store_true", help="Skip ISBNs already written to --out")
    parser.add_argument("--use-curl", action="store_true", help="Fetch via standalone curl (Kitapyurdu's WAF blocks requests)")
    parser.add_argument("--breaker-window", type=int, default=100, help="Stop if this many consecutive results fail")
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")
    failed_out = args.failed_out or args.out.with_name(args.out.stem + "_failed.csv")

    rows = load_rows(args.csv)
    if args.only_isbns:
        wanted = load_isbn_set(args.only_isbns, "isbn13")
        rows = [row for row in rows if row["isbn"].strip() in wanted]
    if args.resume:
        done_isbns = load_isbn_set(args.out, "isbn13")
        rows = [row for row in rows if row["isbn"].strip() not in done_isbns]
    if args.limit:
        step = max(len(rows) // args.limit, 1) if args.sample else 1
        rows = rows[::step][: args.limit]
    total = len(rows)
    logger.info("Scraping categories for %d pages with %d workers", total, args.workers)
    if total == 0:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_is_new = not args.out.exists() or args.out.stat().st_size == 0
    failed_is_new = not failed_out.exists() or failed_out.stat().st_size == 0
    session = build_session(args.workers)
    recent: deque[bool] = deque(maxlen=args.breaker_window)
    done = ok_count = 0
    start = time.monotonic()

    with (
        args.out.open("a", encoding="utf-8", newline="") as out_f,
        failed_out.open("a", encoding="utf-8", newline="") as failed_f,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        out_writer = csv.DictWriter(out_f, fieldnames=OUT_FIELDS)
        failed_writer = csv.DictWriter(failed_f, fieldnames=FAILED_FIELDS)
        if out_is_new:
            out_writer.writeheader()
        if failed_is_new:
            failed_writer.writeheader()

        chunk_size = args.workers * 10
        for chunk_start in range(0, total, chunk_size):
            futures = []
            for row in rows[chunk_start : chunk_start + chunk_size]:
                futures.append(executor.submit(scrape_one, session, row, args.timeout, args.use_curl))
                if args.delay:
                    time.sleep(args.delay)

            for future in as_completed(futures):
                result = future.result()
                done += 1
                recent.append(result["ok"])
                if result["ok"]:
                    ok_count += 1
                    out_writer.writerow({k: result[k] for k in OUT_FIELDS})
                else:
                    failed_writer.writerow({k: result[k] for k in FAILED_FIELDS})

            out_f.flush()
            failed_f.flush()
            elapsed = time.monotonic() - start
            rate = done / elapsed if elapsed else 0
            logger.info(
                "Progress: %d/%d (ok=%d, rate=%.1f/s, eta=%.0fmin)",
                done, total, ok_count, rate, (total - done) / rate / 60 if rate else 0,
            )
            if len(recent) == recent.maxlen and not any(recent):
                logger.error("Circuit breaker: last %d results all failed; stopping. Re-run with --resume.", recent.maxlen)
                return

    logger.info("Done. %d/%d succeeded. Failures logged to %s", ok_count, total, failed_out)


if __name__ == "__main__":
    main()
