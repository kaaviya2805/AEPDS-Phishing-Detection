"""
AEPDS revision, Step 1: live data collection with per-feature extraction-success flags.

- Phishing URLs: uniform random sample of the OpenPhish feed (not first-N).
- Legitimate URLs: Tranco top-1M, stratified over 4 rank bands.
- EVERY sampled URL is kept (dead pages and failed lookups are data, not noise).
- Uses the deployed feature_extractor unchanged; probes only record success/failure.

Run daily for 7+ days:
    python -m src.collect_live_dataset --tranco data/tranco_top1m.csv --n_phish 150 --n_legit 150
Outputs (data/live_archive/<UTC date>/):
    live_features.csv      shareable (hashed + defanged URLs)
    live_urls_private.csv  raw URLs, do NOT publish
    manifest.json          seeds, hashes, package versions
"""
import argparse, csv, hashlib, json, random, threading, time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import dns.resolver
import pandas as pd
import requests
import re
import tldextract

from . import config
from . import feature_extractor as fe

OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"
TL = threading.local()
PLACEHOLDER_FEATURES = ["web_traffic", "Page_Rank", "Google_Index",
                        "Links_pointing_to_page", "Statistical_report"]
LOOKUP_FLAGS = ["ok_ssl", "ok_domain_reg_length", "ok_age_of_domain", "ok_abnormal_url", "ok_dns"]


def _flags():
    if not hasattr(TL, "flags"):
        TL.flags = {}
    return TL.flags


def _wrap_whois(fn_name, flag):
    orig = getattr(fe, fn_name)
    def inner(*a, **k):
        try:
            v = orig(*a, **k)
            _flags()[flag] = True
            return v
        except Exception as e:
            _flags()[flag] = False
            _flags().setdefault("errors", []).append(f"{flag}:{type(e).__name__}")
            raise
    setattr(fe, fn_name, inner)


def install_probes():
    _wrap_whois("f_Domain_registeration_length", "ok_domain_reg_length")
    _wrap_whois("f_age_of_domain", "ok_age_of_domain")
    _wrap_whois("f_Abnormal_URL", "ok_abnormal_url")

    orig_ssl = fe.f_SSLfinal_State
    def ssl_probe(url, full_domain):
        v = orig_ssl(url, full_domain)
        # plain http is a real (-1) signal; for https the original returns -1 only on error
        _flags()["ok_ssl"] = (not url.startswith("https://")) or v != -1
        return v
    fe.f_SSLfinal_State = ssl_probe

    def dns_probe(registered_domain):
        try:
            dns.resolver.resolve(registered_domain, "A")
            _flags()["ok_dns"] = True
            return 1
        except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
            _flags()["ok_dns"] = True            # genuine "no record" answer
            return -1
        except Exception as e:
            _flags()["ok_dns"] = False           # timeout / no nameservers / etc.
            _flags().setdefault("errors", []).append(f"ok_dns:{type(e).__name__}")
            return -1
    fe.f_DNSRecord = dns_probe

    orig_fetch = fe._fetch

    def fetch_probe(url):
        try:
            r = orig_fetch(url)
            txt = r.text or ""

            _flags().update(
                fetch_ok=True,
                http_status=r.status_code,
                final_url=r.url,
                n_redirects=len(r.history),
                html_len=len(txt),
                n_forms=len(re.findall(r"<form\b", txt, re.I)),
                has_password_input=bool(
                    re.search(r"type\s*=\s*['\"]?password", txt, re.I)
                )
            )
            return r

        except Exception as e:
            _flags().update(
                fetch_ok=False,
                http_status="",
                final_url="",
                n_redirects="",
                html_len="",
                n_forms="",
                has_password_input=""
            )
            _flags().setdefault("errors", []).append(
                f"fetch:{type(e).__name__}"
            )
            raise

    fe._fetch = fetch_probe


def collect_one(url, label, source, rank):
    TL.flags = {}
    t0 = time.perf_counter()
    feats, err = None, ""
    try:
        feats = fe.extract_features(url)
    except Exception as e:
        err = type(e).__name__
    f = _flags()
    final_url, status = f.get("final_url", ""), f.get("http_status", "")
    offsite = ""
    if final_url:
        a, b = tldextract.extract(url), tldextract.extract(final_url)
        offsite = (a.domain, a.suffix) != (b.domain, b.suffix)
    row = {
        "url_sha256": hashlib.sha256(url.encode()).hexdigest(),
        "url_defanged": url.replace("http", "hxxp", 1).replace(".", "[.]"),
        "label": label, "label_source": source, "tranco_rank": rank,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "response_time_s": round(time.perf_counter() - t0, 2),
        "extract_error": err,
        "fetch_ok": bool(f.get("fetch_ok", False)), "http_status": status,
        "n_redirects": f.get("n_redirects", ""), "redirected_offsite": offsite,
        "page_alive": bool(f.get("fetch_ok", False)) and isinstance(status, int) and status < 400,
        "lookup_errors": "|".join(f.get("errors", [])),
        "html_len": f.get("html_len", ""),
        "n_forms": f.get("n_forms", ""),
        "has_password_input": f.get("has_password_input", ""),
        "scheme": url.split(":")[0],
        "extractor_version": "v2",
    }
    for k in LOOKUP_FLAGS:
        row[k] = f.get(k, False)
    for name in config.ALL_FEATURES:
        row[name] = feats.get(name, "") if feats else ""
    return row

def resolve_landing(domain):
    """Resolve a Tranco domain to its actual landing URL."""

    for host in (domain, "www." + domain):
        try:
            r = requests.get(
                f"https://{host}",
                headers={"User-Agent": fe.USER_AGENT},
                timeout=fe.REQUEST_TIMEOUT,
                allow_redirects=True
            )

            return r.url

        except Exception:
            continue

    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tranco", required=True)
    ap.add_argument("--n_phish", type=int, default=150)
    ap.add_argument("--n_legit", type=int, default=150)
    ap.add_argument("--seed", type=int, default=int(datetime.now(timezone.utc).strftime("%Y%m%d")))
    ap.add_argument("--out_root", default=str(Path(config.ROOT_DIR) / "data" / "live_archive"))
    args = ap.parse_args()

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(args.out_root) / day
    out_dir.mkdir(parents=True, exist_ok=True)
    features_csv, private_csv = out_dir / "live_features.csv", out_dir / "live_urls_private.csv"
    install_probes()

    resp = requests.get(OPENPHISH_FEED_URL, timeout=20)
    resp.raise_for_status()
    feed = [u.strip() for u in resp.text.splitlines() if u.strip()]
    random.Random(args.seed).shuffle(feed)
    phish = [(u, 1, "openphish_feed", "") for u in feed[: args.n_phish]]

    tr = pd.read_csv(args.tranco, header=None, names=["rank", "domain"])
    strata = [(1, 1_000), (1_001, 10_000), (10_001, 100_000), (100_001, 1_000_000)]
    per, legit, skipped = args.n_legit // len(strata), [], 0
    seen = set()

    for lo, hi in strata:
        sub = tr[
        (tr["rank"] >= lo) &
        (tr["rank"] <= hi)
    ].sample(frac=1, random_state=args.seed)

        strata = [
        (1, 1_000),
        (1_001, 10_000),
        (10_001, 100_000),
        (100_001, 1_000_000)
    ]

    per, legit, skipped = args.n_legit // len(strata), [], 0

    for lo, hi in strata:
        sub = tr[
            (tr["rank"] >= lo) &
            (tr["rank"] <= hi)
        ].sample(frac=1, random_state=args.seed)

        got = 0

        for r, d in zip(sub["rank"], sub["domain"]):
            if got >= per:
                break

            landing = resolve_landing(d)

            if landing is None or landing in seen:
                skipped += 1
                continue

            seen.add(landing)
            legit.append((landing, 0, "tranco_top1m", int(r)))
            got += 1

    todo = phish + legit
    random.Random(args.seed).shuffle(todo)   # interleave classes: no time-of-day confound

    done = set(pd.read_csv(features_csv, usecols=["url_sha256"])["url_sha256"]) if features_csv.exists() else set()
    first = not features_csv.exists()
    with open(features_csv, "a", newline="", encoding="utf-8") as ff, \
         open(private_csv, "a", newline="", encoding="utf-8") as pf:
        fw, pw = None, csv.writer(pf)
        if private_csv.stat().st_size == 0:
            pw.writerow(["url_sha256", "url"])
        for i, (url, label, src, rank) in enumerate(todo, 1):
            if hashlib.sha256(url.encode()).hexdigest() in done:
                continue
            row = collect_one(url, label, src, rank)
            if fw is None:
                fw = csv.DictWriter(ff, fieldnames=list(row.keys()))
                if first:
                    fw.writeheader()
            fw.writerow(row); ff.flush()
            pw.writerow([row["url_sha256"], url]); pf.flush()
            print(f"[{i}/{len(todo)}] label={label} alive={row['page_alive']} "
                  f"ssl_ok={row['ok_ssl']} dns_ok={row['ok_dns']} {row['response_time_s']}s")
            time.sleep(0.3)

    def ver(p):
        try:
            return metadata.version(p)
        except Exception:
            return "unknown"
    manifest = {
        "collected_utc_date": day, "seed": args.seed,
        "n_phish_requested": args.n_phish, "n_legit_requested": args.n_legit,
        "openphish_feed_size": len(feed),
        "openphish_feed_sha256": hashlib.sha256(resp.text.encode()).hexdigest(),
        "tranco_file_sha256": hashlib.sha256(Path(args.tranco).read_bytes()).hexdigest(),
        "tranco_rank_strata": strata,
        "request_timeout_s": fe.REQUEST_TIMEOUT, "user_agent": fe.USER_AGENT,
        "constant_placeholder_features": PLACEHOLDER_FEATURES,
        "packages": {p: ver(p) for p in ["requests", "python-whois", "dnspython", "tldextract", "beautifulsoup4"]},
        "tranco_unreachable_skipped": skipped,
        "extractor_version": "v2",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    df = pd.read_csv(features_csv)
    print("\nURLs per class:\n", df["label"].value_counts().to_string())
    print("\nExtraction success rate by class (1 = phishing):")
    print(df.groupby("label")[["page_alive"] + LOOKUP_FLAGS].mean().round(3).to_string())


if __name__ == "__main__":
    main()