"""
AEPDS - Live feature extractor.

Computes the same 30 features the model was trained on, but from a LIVE
url instead of the static dataset. This is what makes the browser
extension / Flask API actually "real-time" given any URL, this module
fetches the page, inspects its HTML/JS, DNS, WHOIS and certificate, and
returns a feature dict ready for src.train's model to predict on.

Honesty note (please read): a handful of the original 30 features were
defined in 2015 against services that no longer exist as free public
APIs (Alexa traffic rank was shut down in 2022; PageRank, backlink counts
and "Statistical_report" hostlists are now paid/closed data). Those are
implemented as clearly-marked best-effort heuristics with neutral
defaults below, NOT precise reproductions of the original definitions.
Everything else (URL structure, HTML/JS content, DNS, WHOIS, SSL) is a
real, live computation. See README.md "Feature extractor accuracy" for
the full breakdown of which is which.

Requires (see requirements.txt): requests, beautifulsoup4, python-whois,
dnspython, tldextract.
"""

import re
import socket
import ssl
from datetime import datetime, timezone
import time
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from . import config

REQUEST_TIMEOUT = 8
USER_AGENT = "Mozilla/5.0 (AEPDS-FeatureExtractor/1.0)"

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "shorte.st", "rebrand.ly", "cutt.ly", "tiny.cc",
}


def _safe(fn, default):
    """Run an extractor sub-step; on any error, fall back to a neutral
    default rather than letting one flaky lookup (e.g. WHOIS rate-limit)
    kill the whole prediction."""
    try:
        return fn()
    except Exception:
        return default


def _domain_parts(url: str):
    import tldextract
    ext = tldextract.extract(url)
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    full_domain = urlparse(url).netloc.split(":")[0] or registered_domain
    return ext, registered_domain, full_domain


def _fetch(url: str):
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=True)
    return resp


# ---------------------------------------------------------------------------
# URL-string-only features (no network needed)
# ---------------------------------------------------------------------------

def f_having_IP_Address(url, ext, registered_domain, full_domain):
    ip_pattern = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
    return -1 if ip_pattern.match(full_domain) else 1


def f_URL_Length(url, *_):
    n = len(url)
    if n < 54:
        return 1
    elif n <= 75:
        return 0
    return -1


def f_Shortining_Service(url, ext, registered_domain, full_domain):
    return -1 if registered_domain in SHORTENER_DOMAINS else 1


def f_having_At_Symbol(url, *_):
    return -1 if "@" in url else 1


def f_double_slash_redirecting(url, *_):
    return -1 if url.rfind("//") > 7 else 1


def f_Prefix_Suffix(url, ext, registered_domain, full_domain):
    return -1 if "-" in full_domain else 1


def f_having_Sub_Domain(url, ext, registered_domain, full_domain):
    sub = ext.subdomain
    if not sub or sub == "www":
        return 1
    dots = sub.count(".") + 1
    return 0 if dots == 1 else -1


def f_port(url, *_):
    parsed = urlparse(url)
    port = parsed.port
    if port is None or port in (80, 443):
        return 1
    return -1


def f_HTTPS_token(url, ext, registered_domain, full_domain):
    # Suspicious when the literal word "https" is stuffed into the domain
    # itself (e.g. "https-secure-paypal.com"), not when it's just the scheme.
    return -1 if "https" in full_domain.lower() else 1


# ---------------------------------------------------------------------------
# Network-dependent features
# ---------------------------------------------------------------------------

def f_SSLfinal_State(url, full_domain):
    if not url.startswith("https://"):
        return -1
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((full_domain, 443), timeout=REQUEST_TIMEOUT) as sock:
            with ctx.wrap_socket(sock, server_hostname=full_domain) as ssock:
                cert = ssock.getpeercert()
        not_after = datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z")
        issuer = dict(x[0] for x in cert.get("issuer", []))
        trusted_issuers = ("Let's Encrypt", "DigiCert", "GlobalSign", "GoDaddy",
                            "Sectigo", "Amazon", "Google Trust Services", "Cloudflare")
        is_trusted = any(t in issuer.get("organizationName", "") for t in trusted_issuers)
        long_lived = (not_after - datetime.utcnow()).days > 30
        return 1 if (is_trusted and long_lived) else 0
    except Exception:
        return -1


_WHOIS_CACHE = {}


def _whois_lookup(domain, ok_ttl=86400, fail_ttl=60):
    """Perform and cache WHOIS lookup with one retry."""

    now = time.time()
    hit = _WHOIS_CACHE.get(domain)

    if hit:
        ts, rec = hit

        if now - ts < (fail_ttl if isinstance(rec, Exception) else ok_ttl):
            if isinstance(rec, Exception):
                raise rec
            return rec

    import whois

    rec, last = None, None

    for _ in range(2):
        try:
            rec = whois.whois(domain)
            break
        except Exception as e:
            last = e
            time.sleep(1.0)

    if len(_WHOIS_CACHE) > 5000:
        _WHOIS_CACHE.clear()

    _WHOIS_CACHE[domain] = (
        now,
        rec if rec is not None else last
    )

    if rec is None:
        raise last

    return rec


def _as_naive_dt(value):
    """Convert WHOIS dates into timezone-naive UTC datetime."""

    if isinstance(value, (list, tuple)):
        value = next((v for v in value if v), None)

    if value is None:
        return None

    if isinstance(value, str):
        from dateutil import parser as _dp
        value = _dp.parse(value)

    if getattr(value, "tzinfo", None) is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)

    return value


def _now_naive_utc():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def f_Domain_registeration_length(registered_domain):

    expiry = _as_naive_dt(
        _whois_lookup(registered_domain).expiration_date
    )

    if expiry is None:
        return -1

    return 1 if (expiry - _now_naive_utc()).days > 365 else -1


def f_age_of_domain(registered_domain):

    created = _as_naive_dt(
        _whois_lookup(registered_domain).creation_date
    )

    if created is None:
        return -1

    return 1 if (_now_naive_utc() - created).days >= 180 else -1


def f_Abnormal_URL(registered_domain, full_domain):

    name = _whois_lookup(registered_domain).domain_name or ""

    if isinstance(name, list):
        name = name[0] if name else ""

    return 1 if name and registered_domain.lower() in str(name).lower() else -1

def f_DNSRecord(registered_domain):
    import dns.resolver
    try:
        dns.resolver.resolve(registered_domain, "A")
        return 1
    except Exception:
        return -1


def f_Redirect(resp):
    n = len(resp.history)
    if n <= 1:
        return 1
    elif n <= 3:
        return 0
    return -1


# ---------------------------------------------------------------------------
# Page-content features (need the fetched HTML)
# ---------------------------------------------------------------------------

def _link_domain(href, base_domain):
    if not href or href.startswith("#") or href.lower().startswith("javascript:"):
        return None
    try:
        netloc = urlparse(href).netloc
        return netloc if netloc else base_domain  # relative link -> same domain
    except Exception:
        return base_domain


def f_Favicon(soup, base_domain):
    icon = soup.find("link", rel=lambda v: v and "icon" in v.lower())
    if icon and icon.get("href"):
        netloc = _link_domain(icon["href"], base_domain)
        return 1 if (netloc is None or base_domain in netloc) else -1
    return 1  # no favicon declared isn't inherently suspicious


def _external_ratio(tags, attr, base_domain):
    total, external = 0, 0
    for tag in tags:
        src = tag.get(attr)
        if not src:
            continue
        total += 1
        netloc = _link_domain(src, base_domain)
        if netloc and base_domain not in netloc:
            external += 1
    if total == 0:
        return 0.0
    return external / total


def f_Request_URL(soup, base_domain):
    tags = soup.find_all(["img", "script", "video", "audio", "embed", "source"])
    ratio = _external_ratio(tags, "src", base_domain)
    if ratio < 0.22:
        return 1
    elif ratio <= 0.61:
        return 0
    return -1


def f_URL_of_Anchor(soup, base_domain):
    anchors = soup.find_all("a")
    if not anchors:
        return 0
    bad = 0
    for a in anchors:
        href = a.get("href")
        if not href or href in ("#", "") or href.lower().startswith("javascript:void"):
            bad += 1
            continue
        netloc = _link_domain(href, base_domain)
        if netloc and base_domain not in netloc:
            bad += 1
    ratio = bad / len(anchors)
    if ratio < 0.31:
        return 1
    elif ratio <= 0.67:
        return 0
    return -1


def f_Links_in_tags(soup, base_domain):
    tags = soup.find_all(["meta", "script", "link"])
    # meta/script/link mix href and src depending on tag type
    total, external = 0, 0
    for tag in tags:
        src = tag.get("href") or tag.get("src")
        if not src:
            continue
        total += 1
        netloc = _link_domain(src, base_domain)
        if netloc and base_domain not in netloc:
            external += 1
    ratio = (external / total) if total else 0.0
    if ratio < 0.17:
        return 1
    elif ratio <= 0.81:
        return 0
    return -1


def f_SFH(soup, base_domain):
    forms = soup.find_all("form")
    if not forms:
        return 1
    action = forms[0].get("action", "")
    if action.strip() in ("", "about:blank"):
        return -1
    netloc = _link_domain(action, base_domain)
    if netloc and base_domain not in netloc:
        return 0
    return 1


def f_Submitting_to_email(soup, *_):
    forms = soup.find_all("form")
    for form in forms:
        action = form.get("action", "") or ""
        if "mailto:" in action.lower():
            return -1
    return 1


def f_on_mouseover(html, *_):
    return -1 if re.search(r"onmouseover\s*=.*window\.status", html, re.I) else 1


def f_RightClick(html, *_):
    return -1 if re.search(r"oncontextmenu\s*=\s*[\"']?return\s+false", html, re.I) else 1


def f_popUpWidnow(html, *_):
    return -1 if re.search(r"window\.open\s*\(", html) and re.search(r"<input", html, re.I) else 1


def f_Iframe(soup, *_):
    iframes = soup.find_all("iframe")
    for f in iframes:
        border = (f.get("frameborder") or f.get("style") or "")
        if "0" in str(border) or "none" in str(border).lower():
            return -1
    return -1 if iframes else 1


# ---------------------------------------------------------------------------
# Best-effort heuristic placeholders (see module docstring)
# ---------------------------------------------------------------------------

def f_web_traffic(*_):
    return 0  # Alexa rank API no longer exists; neutral default


def f_Page_Rank(*_):
    return 0  # plug in Open PageRank API (free tier) here if you have a key


def f_Google_Index(*_):
    return 1  # optimistic default; most sites (legit or phishing) are indexed


def f_Links_pointing_to_page(*_):
    return 0  # backlink count needs a paid SEO API (Moz/Ahrefs/Majestic)


def f_Statistical_report(registered_domain):
    # Plug in a PhishTank / OpenPhish hostname check here if you have API access.
    return 1


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def extract_features(url: str) -> dict:
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    ext, registered_domain, full_domain = _domain_parts(url)

    features = {
        "having_IP_Address": f_having_IP_Address(url, ext, registered_domain, full_domain),
        "URL_Length": f_URL_Length(url),
        "Shortining_Service": f_Shortining_Service(url, ext, registered_domain, full_domain),
        "having_At_Symbol": f_having_At_Symbol(url),
        "double_slash_redirecting": f_double_slash_redirecting(url),
        "Prefix_Suffix": f_Prefix_Suffix(url, ext, registered_domain, full_domain),
        "having_Sub_Domain": f_having_Sub_Domain(url, ext, registered_domain, full_domain),
        "port": f_port(url),
        "HTTPS_token": f_HTTPS_token(url, ext, registered_domain, full_domain),
    }

    features["SSLfinal_State"] = _safe(lambda: f_SSLfinal_State(url, full_domain), -1)
    features["Domain_registeration_length"] = _safe(
        lambda: f_Domain_registeration_length(registered_domain), -1)
    features["age_of_domain"] = _safe(lambda: f_age_of_domain(registered_domain), -1)
    features["Abnormal_URL"] = _safe(
        lambda: f_Abnormal_URL(registered_domain, full_domain), -1)
    features["DNSRecord"] = _safe(lambda: f_DNSRecord(registered_domain), -1)

    resp = _safe(lambda: _fetch(url), None)
    if resp is not None:
        features["Redirect"] = f_Redirect(resp)
        html = resp.text
        soup = BeautifulSoup(html, "html.parser")
        base_domain = registered_domain

        features["Favicon"] = _safe(lambda: f_Favicon(soup, base_domain), 1)
        features["Request_URL"] = _safe(lambda: f_Request_URL(soup, base_domain), 0)
        features["URL_of_Anchor"] = _safe(lambda: f_URL_of_Anchor(soup, base_domain), 0)
        features["Links_in_tags"] = _safe(lambda: f_Links_in_tags(soup, base_domain), 0)
        features["SFH"] = _safe(lambda: f_SFH(soup, base_domain), -1)
        features["Submitting_to_email"] = _safe(lambda: f_Submitting_to_email(soup), 1)
        features["on_mouseover"] = _safe(lambda: f_on_mouseover(html), 1)
        features["RightClick"] = _safe(lambda: f_RightClick(html), 1)
        features["popUpWidnow"] = _safe(lambda: f_popUpWidnow(html), 1)
        features["Iframe"] = _safe(lambda: f_Iframe(soup), 1)
    else:
        # page unreachable -- treat content-derived features conservatively
        for name in ("Redirect", "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags",
                     "SFH", "Submitting_to_email", "on_mouseover", "RightClick",
                     "popUpWidnow", "Iframe"):
            features[name] = -1

    features["web_traffic"] = f_web_traffic()
    features["Page_Rank"] = f_Page_Rank()
    features["Google_Index"] = f_Google_Index()
    features["Links_pointing_to_page"] = f_Links_pointing_to_page()
    features["Statistical_report"] = f_Statistical_report(registered_domain)

    # guarantee every feature the model expects is present
    for name in config.ALL_FEATURES:
        features.setdefault(name, 0)

    return features


if __name__ == "__main__":
    import sys
    import json
    target = sys.argv[1] if len(sys.argv) > 1 else "https://www.example.com"
    print(json.dumps(extract_features(target), indent=2))
