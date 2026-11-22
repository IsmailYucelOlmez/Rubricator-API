import logging
from urllib.parse import urlsplit

import requests

logger = logging.getLogger(__name__)

# Kitapyurdu's WAF blocks Supabase Edge Functions' (Deno Deploy) datacenter
# IP range outright (confirmed: identical requests get 403 from there but
# 200 from this service's own IP). This datasource lets scrape-tr-books
# relay its fetches through here instead. Locked to an explicit host
# allowlist — an authenticated arbitrary-URL fetch would otherwise be an
# SSRF/open-proxy risk if the shared API key ever leaked. Add a new host
# here when scrape-tr-books adds a new `BookSource`.
ALLOWED_HOSTS = {
    "www.kitapyurdu.com",
    "kitapyurdu.com",
    "www.dr.com.tr",
    "dr.com.tr",
}
HTTPS_PORT = 443
MAX_REDIRECTS = 5
TIMEOUT_SECONDS = 15

_BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
}


class DisallowedHostError(ValueError):
    """Raised when a requested or redirected-to URL isn't on the allowlist."""


def _allowed_target(url: str) -> str:
    """Returns the normalized URL to request, or raises [DisallowedHostError].

    The check runs on the URL as requests will send it, and that same string is
    what gets fetched, so validation and connection can't disagree on the host.
    """
    try:
        target = requests.Request("GET", url).prepare().url or ""
        parts = urlsplit(target)
        allowed = (
            parts.scheme == "https"
            and parts.hostname in ALLOWED_HOSTS
            and parts.port in (None, HTTPS_PORT)
            and parts.username is None
        )
    except (ValueError, requests.RequestException) as error:
        raise DisallowedHostError("URL is not valid for relay") from error
    if not allowed:
        # No URL in the message: for a redirect it was chosen by the upstream, not the caller.
        raise DisallowedHostError("Host not allowed for relay")
    return target


def fetch(url: str) -> tuple[int, str]:
    """Fetches [url] with browser-like headers and returns (status_code, body).

    Never raises for a non-2xx upstream response — callers (the Deno
    scrape-tr-books function) decide what a given status code means, mirroring
    how it already handles a direct fetch. Redirects are followed by hand so
    every hop passes the allowlist. Raises [DisallowedHostError] for a URL or
    redirect outside it, and lets network-level exceptions (timeout,
    connection error, too many redirects) propagate as-is.
    """
    target = _allowed_target(url)
    # A session, so cookies set along a redirect chain reach the next hop.
    with requests.Session() as session:
        for _ in range(MAX_REDIRECTS + 1):
            headers = {**_BASE_HEADERS, "Referer": f"https://{urlsplit(target).hostname}/"}
            try:
                response = session.get(
                    target, headers=headers, timeout=TIMEOUT_SECONDS, allow_redirects=False
                )
            except requests.RequestException:
                raise
            except ValueError as error:
                # requests parses Location even when not following it; a malformed one raises here.
                raise DisallowedHostError("Redirect target is not valid") from error
            if response.next is None:
                return response.status_code, response.text
            target = _allowed_target(response.next.url or "")
    raise requests.TooManyRedirects(f"More than {MAX_REDIRECTS} redirects")
