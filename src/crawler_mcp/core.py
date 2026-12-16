"""
Crawler core: framework-independent logic shared by the MCP server (and any other front end).

Nothing in this module prints to stdout, because with the MCP stdio transport
stdout carries the protocol messages.
"""

import asyncio
import ipaddress
import os
import re
from urllib.parse import unquote, urldefrag, urljoin, urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig

# ────────────── Settings (can be overridden with environment variables) ──────────────
MAX_CONCURRENT_PAGES = int(os.getenv("MAX_CONCURRENT_PAGES", "5"))  # pages open at once
MAX_SUBPAGES = int(os.getenv("MAX_SUBPAGES", "3"))  # extra pages per domain (0 = homepage only)
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "10"))  # max domains per tool call
PAGE_TIMEOUT_MS = int(os.getenv("PAGE_TIMEOUT_MS", "30000"))
DOMAIN_TIMEOUT_S = int(os.getenv("DOMAIN_TIMEOUT_S", "120"))  # hard limit for one whole domain
MAX_HTML_CHARS = 2_000_000  # ignore anything beyond this per page (regex safety)

MAX_PHONES = 6
MAX_LI_PEOPLE = 10
MAX_LI_COMPANY = 3

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# ────────────── Regexes ──────────────
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}")
MAILTO_RE = re.compile(r"mailto:\s*([^\"'?>\s]+)", re.I)
# "%" is allowed so that URL-encoded spaces (%20) inside tel: links are captured
TEL_RE = re.compile(r"tel:\s*([+0-9()\-.\s%]{6,30})", re.I)
PHONE_RE = re.compile(r"(?:\+|00)\d[\d\s().\-]{7,20}\d")
LI_PERSON_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+", re.I)
LI_COMPANY_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/company/[A-Za-z0-9\-_%]+", re.I)
# Cloudflare "email protection": the address is hidden as a hex string
CFEMAIL_RE = re.compile(r"(?:data-cfemail=[\"']|email-protection#)([0-9a-fA-F]{6,})")
# Junk prefixes produced by JSON-escaped HTML, e.g. "u003einfo@site.com"
LEADING_JUNK_RE = re.compile(r"^(?:u003[ce]|x3[ce])")
DOMAIN_RE = re.compile(r"^(?!-)[\w-]+(?:\.[\w-]+)+$")

EMAIL_BLOCKED_HOSTS = ("sentry.io", "wixpress.com", "example.com", "domain.com")
# "logo@2x.png" looks like an email to the regex; drop anything ending in an asset extension
ASSET_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js",
                  ".woff", ".woff2", ".ico", ".pdf")

# Internal links containing these words are worth crawling (earlier = higher priority)
PRIORITY_KEYWORDS = ("contact", "kontakt", "team", "leadership", "management", "about",
                     "impressum", "imprint", "people", "founder", "company")


# ────────────── Domain helpers ──────────────
def normalize_domain(value):
    """Turn 'https://www.Example.com:8080/path' into 'example.com' (or None if empty)."""
    value = (value or "").strip()
    if not value:
        return None
    if "//" not in value:
        value = "//" + value  # lets urlparse treat the input as a host
    host = urlparse(value).hostname
    if not host:
        return None
    host = host.lower().rstrip(".")
    # Strip only a *leading* "www." (the old str.replace broke hosts like "newwww.com")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def is_valid_public_domain(host):
    """Basic SSRF guard: reject localhost, internal suffixes and raw IP addresses."""
    if host == "localhost" or host.endswith((".local", ".localhost", ".internal", ".lan")):
        return False
    try:
        ipaddress.ip_address(host)
        return False  # raw IPs (private or public) are not accepted as "domains"
    except ValueError:
        pass
    return bool(DOMAIN_RE.match(host))


def bare_host(url):
    """Hostname of a URL without a leading 'www.'."""
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


# ────────────── Cleaning helpers ──────────────
def decode_cfemail(hex_string):
    """Decode a Cloudflare-obfuscated email (first byte is the XOR key)."""
    try:
        key = int(hex_string[:2], 16)
        return "".join(
            chr(int(hex_string[i:i + 2], 16) ^ key) for i in range(2, len(hex_string), 2)
        )
    except ValueError:
        return ""


def host_matches(host, domain):
    return host == domain or host.endswith("." + domain)


def clean_emails(candidates, domain):
    """Normalize, filter and sort emails (addresses on the target domain come first)."""
    out = set()
    for raw in candidates:
        email = unquote(raw).strip().strip(".,;:()<>[]\"'").lower()
        email = LEADING_JUNK_RE.sub("", email)
        if not email or len(email) > 90 or email.count("@") != 1:
            continue
        if email.endswith(ASSET_SUFFIXES):
            continue
        local, host = email.split("@")
        if not local or "." not in host:
            continue
        if any(host_matches(host, blocked) for blocked in EMAIL_BLOCKED_HOSTS):
            continue
        out.add(email)
    return sorted(out, key=lambda e: (not host_matches(e.split("@")[1], domain), e))


def clean_phones(candidates):
    """Deduplicate phones by their digits, keep first-seen order (tel: links come first)."""
    seen = {}
    for raw in candidates:
        phone = re.sub(r"\s+", " ", unquote(raw)).strip(" .-")
        digits = re.sub(r"\D", "", phone)
        if 8 <= len(digits) <= 15 and digits not in seen:
            seen[digits] = phone
    return list(seen.values())[:MAX_PHONES]


def dedupe_urls(urls, limit):
    """Case-insensitive, trailing-slash-insensitive dedupe that keeps first-seen order."""
    seen = {}
    for url in urls:
        seen.setdefault(url.lower().rstrip("/"), None)
    return list(seen)[:limit]


def get_markdown(result):
    """Return raw markdown for both old (str) and new (object) crawl4ai result formats."""
    md = getattr(result, "markdown", None)
    if md is None:
        return ""
    raw = getattr(md, "raw_markdown", None)
    if isinstance(raw, str):
        return raw
    return md if isinstance(md, str) else ""


# ────────────── Extraction ──────────────
def extract_page_data(result, domain):
    """Pull raw (uncleaned) emails, phones and LinkedIn URLs out of one crawled page."""
    html = (getattr(result, "html", "") or "")[:MAX_HTML_CHARS]
    md = get_markdown(result)[:MAX_HTML_CHARS]
    blob = md + "\n" + html

    emails = set()
    for value in MAILTO_RE.findall(html):
        emails.update(re.split(r"[,;]", unquote(value)))  # mailto: may hold several addresses
    emails.update(decode_cfemail(h) for h in CFEMAIL_RE.findall(html))
    emails.update(EMAIL_RE.findall(md))
    emails.update(EMAIL_RE.findall(html))

    # tel: links are the most reliable source, so they go first
    phones = [unquote(v) for v in TEL_RE.findall(html)]
    phones += PHONE_RE.findall(md)

    return {
        "emails": emails,
        "phones": phones,
        "li_people": LI_PERSON_RE.findall(blob),
        "li_company": LI_COMPANY_RE.findall(blob),
    }


def pick_subpages(result, page_url, limit):
    """Choose the most promising internal links (contact/about/team...) from the homepage."""
    if limit <= 0:
        return []
    links = getattr(result, "links", None) or {}
    internal = links.get("internal", []) if isinstance(links, dict) else []
    base = bare_host(page_url)
    home_key = page_url.rstrip("/")

    candidates = {}
    for link in internal:
        href = link.get("href") if isinstance(link, dict) else link
        if not href:
            continue
        url, _ = urldefrag(urljoin(page_url, href))
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or bare_host(url) != base:
            continue
        path = parsed.path.lower()
        if url.rstrip("/") == home_key or path.endswith(ASSET_SUFFIXES):
            continue
        ranks = [i for i, kw in enumerate(PRIORITY_KEYWORDS) if kw in path]
        if not ranks:
            continue
        # Same page can appear twice with/without a trailing slash; keep one
        candidates.setdefault(url.rstrip("/"), (min(ranks), len(url), url))

    return [url for _, _, url in sorted(candidates.values())][:limit]


# ────────────── Crawling ──────────────
BROWSER_CONFIG = BrowserConfig(
    headless=True,
    text_mode=True,
    light_mode=True,
    user_agent=USER_AGENT,
    verbose=False,  # stdout belongs to the MCP protocol; never print to it
)


def make_run_config():
    # A fresh config per call, because many pages are crawled concurrently
    return CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=1,
        excluded_tags=["script", "style", "noscript"],
        page_timeout=PAGE_TIMEOUT_MS,
        wait_until="domcontentloaded",
        verbose=False,
    )


async def fetch(crawler, url, semaphore):
    """Crawl one URL. Returns (result, None) on success or (None, error_message) on failure."""
    async with semaphore:  # limits how many pages are open in the shared browser
        try:
            result = await crawler.arun(url=url, config=make_run_config())
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
    if not getattr(result, "success", False):
        return None, getattr(result, "error_message", None) or "Unknown error"
    return result, None


async def fetch_homepage(crawler, domain, semaphore):
    """Try https://domain, then https://www.domain, then http://domain."""
    last_error = "Unknown error"
    for url in (f"https://{domain}", f"https://www.{domain}", f"http://{domain}"):
        result, error = await fetch(crawler, url, semaphore)
        if result is not None:
            return result, url, None
        last_error = error
        # A timeout means the server is slow/dead; retrying other variants only wastes time
        if "timeout" in error.lower() or "timed out" in error.lower():
            break
    return None, None, last_error


async def crawl_domain(crawler, domain, semaphore):
    """Crawl a domain (homepage + priority subpages) and merge the extracted data."""
    try:
        result, home_url, error = await fetch_homepage(crawler, domain, semaphore)
        if result is None:
            return {"success": False, "domain": domain, "error": error}

        final_home = getattr(result, "redirected_url", None) or home_url
        pages = [(final_home, result)]

        subpage_urls = pick_subpages(result, final_home, MAX_SUBPAGES)
        if subpage_urls:
            fetched = await asyncio.gather(*(fetch(crawler, u, semaphore) for u in subpage_urls))
            pages += [(u, res) for u, (res, _) in zip(subpage_urls, fetched) if res is not None]

        emails, phones, li_people, li_company = set(), [], [], []
        for _, page in pages:
            data = extract_page_data(page, domain)
            emails |= data["emails"]
            phones += data["phones"]
            li_people += data["li_people"]
            li_company += data["li_company"]

        return {
            "success": True,
            "domain": domain,
            "homepage": home_url,
            "pages_crawled": [url for url, _ in pages],
            "emails": clean_emails(emails, domain),
            "phones": clean_phones(phones),
            "linkedin_people": dedupe_urls(li_people, MAX_LI_PEOPLE),
            "linkedin_company": dedupe_urls(li_company, MAX_LI_COMPANY),
        }
    except Exception as exc:
        return {"success": False, "domain": domain, "error": f"{type(exc).__name__}: {exc}"}


async def crawl_with_timeout(crawler, domain, semaphore):
    """Hard time limit per domain so one stuck site can never block a whole batch."""
    try:
        return await asyncio.wait_for(crawl_domain(crawler, domain, semaphore), DOMAIN_TIMEOUT_S)
    except asyncio.TimeoutError:
        return {"success": False, "domain": domain, "error": f"Timeout after {DOMAIN_TIMEOUT_S}s"}


# ────────────── Service (one shared browser) ──────────────
class CrawlerService:
    """Owns the shared browser. Call start() once, close() once, crawl_many() as often as needed."""

    def __init__(self):
        self._crawler = None
        self._semaphore = None

    async def start(self):
        self._crawler = AsyncWebCrawler(config=BROWSER_CONFIG)
        await self._crawler.start()
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_PAGES)

    async def close(self):
        if self._crawler is not None:
            await self._crawler.close()
            self._crawler = None

    async def crawl_many(self, items):
        """Crawl several domains/URLs concurrently. Returns one result dict per input, in order."""

        async def run(item):
            domain = normalize_domain(item) if isinstance(item, str) else None
            if not domain or not is_valid_public_domain(domain):
                return {"success": False, "domain": str(item), "error": "Invalid or non-public domain"}
            return await crawl_with_timeout(self._crawler, domain, self._semaphore)

        return await asyncio.gather(*(run(item) for item in items))