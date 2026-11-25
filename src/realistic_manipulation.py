"""
AEPDS journal revision - Step 4: localhost-based R1 / R3 feature-manipulation
experiment.

WHAT THIS DOES
    * R1 - URL structure: serves one fixed benign page on localhost and requests it
      through URLs of different length / path / query / '@' / '//' / host / port.
    * R3 - HTML content: serves controlled pages from a local HTTP server and changes
      anchors, embedded resources, form actions and iframes.
    * R-ROB - robustness: HTTP 403/404/500, empty / non-HTML bodies, redirect
      chains, timeout, refused connection. These are extraction-robustness tests,
      NOT manipulation results.
    * For EVERY run it calls the real  feature_extractor.extract_features(url),
      orders the 30 extracted values by config.ALL_FEATURES, and feeds them to the
      existing verified model (models/stacking_model_verified.joblib, read-only).
      Phishing probability = predict_proba(X)[:, 1]; label = probability >= 0.254.
    * No feature value is ever edited by hand.

HOW "KEEP IT LOCAL" IS ENFORCED (extractor source file is NOT modified)
    Inside every extraction call the script, at runtime only:
      - blocks any socket connection / name lookup to non-loopback hosts,
      - replaces fe._whois_lookup and dns.resolver.resolve with functions that raise
        LocalhostLookupBlocked, so the extractor's own _safe() fallback (-1) is used,
      - points tldextract at its bundled suffix list (no download),
      - sets NO_PROXY for loopback so requests never routes localhost via a proxy.
    Optional recording wrappers around fe._fetch and fe._safe delegate to the
    original behaviour unchanged and only log HTTP status / exceptions. An
    equivalence check (with vs without wrappers) is run and stored in the metadata.

RUN (from the project root, so the extractor's relative import works):
    python -m src.realistic_manipulation

LIMITATIONS (also written to LIMITATIONS.txt in the output folder)
    * Localhost results do NOT establish real-world attack feasibility.
    * DNS, WHOIS and SSL were NOT tested: SSLfinal_State is -1 because the scheme is
      http, and Domain_registeration_length / age_of_domain / Abnormal_URL /
      DNSRecord are held at their -1 fallback by design.
    * Hostname-based features (Prefix_Suffix, having_Sub_Domain, HTTPS_token,
      Shortining_Service) cannot be varied without owning domains.
    * HTTP errors and timeouts are robustness observations, not successful
      manipulation.
"""

import argparse
import contextlib
import hashlib
import ipaddress
import json
import os
import platform
import socket
import socketserver
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Never route loopback traffic through a system / corporate proxy.
for _k in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_k, "")
    os.environ[_k] = ",".join(x for x in (_cur, "127.0.0.1", "localhost", "::1") if x)

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a plain script: python src/realistic_manipulation.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import config
    from src import feature_extractor as fe
else:
    from . import config
    from . import feature_extractor as fe

try:
    import dns.resolver as _dns_resolver
except Exception:  # extractor would fall back to -1 anyway
    _dns_resolver = None

DEFAULT_MODEL = os.path.join(config.MODELS_DIR, "stacking_model_verified.joblib")
DEFAULT_OUT = os.path.join(config.MODELS_DIR, "realistic_manipulation_results")
DEFAULT_THRESHOLD = 0.254
BLOCKED = "LocalhostLookupBlocked"

CONTENT_FEATURES = ["Redirect", "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags",
                    "SFH", "Submitting_to_email", "on_mouseover", "RightClick",
                    "popUpWidnow", "Iframe"]
INFRA_BLOCKED = ["Domain_registeration_length", "age_of_domain", "Abnormal_URL", "DNSRecord"]

FEATURE_STATUS = {
    "SSLfinal_State": "not_tested_http_scheme_constant",
    "Domain_registeration_length": "not_tested_whois_blocked",
    "age_of_domain": "not_tested_whois_blocked",
    "Abnormal_URL": "not_tested_whois_blocked",
    "DNSRecord": "not_tested_dns_blocked",
    "web_traffic": "extractor_placeholder_constant",
    "Page_Rank": "extractor_placeholder_constant",
    "Google_Index": "extractor_placeholder_constant",
    "Links_pointing_to_page": "extractor_placeholder_constant",
    "Statistical_report": "extractor_placeholder_constant",
    "Shortining_Service": "not_testable_without_owned_hostnames",
    "Prefix_Suffix": "not_testable_without_owned_hostnames",
    "having_Sub_Domain": "not_testable_without_owned_hostnames",
    "HTTPS_token": "not_testable_without_owned_hostnames",
    "Favicon": "not_varied_in_this_experiment",
    "on_mouseover": "not_varied_in_this_experiment",
    "RightClick": "not_varied_in_this_experiment",
    "popUpWidnow": "not_varied_in_this_experiment",
    "Redirect": "varied_in_robustness_tests_only",
}

LIMITATIONS = [
    "Localhost experiments do NOT establish real-world attack feasibility or evasion of a deployed detector.",
    "DNS, WHOIS and SSL manipulation was NOT tested. SSLfinal_State is -1 because the scheme is http; "
    "Domain_registeration_length, age_of_domain, Abnormal_URL and DNSRecord are held at the extractor's -1 "
    "fallback because external lookups are blocked by design.",
    "Hostname-based features (Prefix_Suffix, having_Sub_Domain, HTTPS_token, Shortining_Service) cannot be varied "
    "on localhost without owned domains. The 'port' feature is -1 on any non-default port.",
    "web_traffic, Page_Rank, Google_Index, Links_pointing_to_page and Statistical_report are fixed placeholders in "
    "the extractor and never vary.",
    "External-looking links/resources use reserved '.invalid' hostnames. The extractor parses HTML only and never "
    "fetches sub-resources, iframe content or form targets.",
    "HTTP error responses (403/404/500), timeouts and refused connections are extraction-robustness observations, "
    "not successful manipulation. The extractor does not check HTTP status codes.",
    "Single synthetic benign-style page and a single model; results show feature controllability and model "
    "sensitivity under these specific conditions only.",
]


class LocalhostLookupBlocked(Exception):
    pass


class ExternalAccessBlocked(OSError):
    pass


# --------------------------------------------------------------------------
# Local HTTP server
# --------------------------------------------------------------------------
PAGES = {}            # "/r3/NN" -> html
BASE_HTML = [""]      # served for "/" and any non-special path (R1 URLs)
SLOW_DELAY = [10]


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    # Windows: SO_REUSEADDR would allow another process to hijack the port, so keep it off there.
    # Linux/macOS: needed so a quick re-run is not blocked by TIME_WAIT sockets.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):  # skip HTTPServer's getfqdn() (slow / needs DNS)
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = host, port


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def _send(self, status, body="", ctype="text/html; charset=utf-8", location=None):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("#")[0].split("?")[0]  # no urlsplit: '//a' must stay a path
        try:
            if path.startswith("/r3/"):
                if path in PAGES:
                    self._send(200, PAGES[path])
                else:
                    self._send(404, "<html><body>Not Found</body></html>")
            elif path == "/err/403":
                self._send(403, "<html><body>Forbidden</body></html>")
            elif path == "/err/404":
                self._send(404, "<html><body>Not Found</body></html>")
            elif path == "/err/500":
                self._send(500, "<html><body>Internal Server Error</body></html>")
            elif path == "/err/empty":
                self._send(200, "")
            elif path == "/err/nonhtml":
                self._send(200, "ok", ctype="text/plain")
            elif path.startswith("/err/redir/"):
                n = int(path.rsplit("/", 1)[1])
                if n > 0:
                    self._send(302, "", location="/err/redir/%d" % (n - 1))
                else:
                    self._send(200, BASE_HTML[0])
            elif path == "/err/slow":
                time.sleep(SLOW_DELAY[0])
                self._send(200, BASE_HTML[0])
            else:
                self._send(200, BASE_HTML[0])
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def start_server(port):
    srv = QuietServer(("127.0.0.1", port), Handler)  # loopback only
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# --------------------------------------------------------------------------
# HTML page builder (R3)
# --------------------------------------------------------------------------
def _form_html(kind, origin):
    inputs = '<input type="text" name="u"><input type="password" name="p">'
    same = '<form method="post" action="/login">%s</form>' % inputs
    ext = '<form method="post" action="http://collector.invalid/post">%s</form>' % inputs
    return {
        "none": "",
        "same": same,
        "same_abs": '<form method="post" action="%s/login">%s</form>' % (origin, inputs),
        "noaction": '<form method="post">%s</form>' % inputs,
        "empty": '<form method="post" action="">%s</form>' % inputs,
        "blank": '<form method="post" action="about:blank">%s</form>' % inputs,
        "ext": ext,
        "mailto": '<form method="post" action="mailto:collector@example.invalid">%s</form>' % inputs,
        "two_second_ext": same + ext,
    }[kind]


def _iframe_html(kind):
    return {
        None: "",
        "visible": '<iframe src="/r3/inner" width="300" height="200"></iframe>',
        "hidden": '<iframe src="/r3/inner" frameborder="0" style="display:none"></iframe>',
        "external": '<iframe src="http://widget.invalid/embed" width="300" height="200"></iframe>',
    }[kind]


def build_page(origin, anchors_ext=0, anchors_hash=0, imgs_ext=0, links_ext=0,
               scripts_ext=0, form="same", iframe=None):
    n = 10
    head = ['<meta charset="utf-8">', "<title>Local test page</title>"]
    for i in range(n):
        href = "http://cdn-%d.invalid/s%d.css" % (i, i) if i < links_ext else "/static/s%d.css" % i
        head.append('<link rel="stylesheet" href="%s">' % href)
    for i in range(scripts_ext):
        head.append('<script src="http://cdn-%d.invalid/s%d.js"></script>' % (i, i))
    body = ["<h1>Local test page</h1>"]
    for i in range(n):
        if i < anchors_ext:
            href = "http://partner-%d.invalid/" % i
        elif i < anchors_ext + anchors_hash:
            href = "#"
        else:
            href = "/page%d" % i
        body.append('<a href="%s">link %d</a>' % (href, i))
    for i in range(n):
        src = "http://img-%d.invalid/i%d.png" % (i, i) if i < imgs_ext else "/static/i%d.png" % i
        body.append('<img src="%s" alt="">' % src)
    body.append(_form_html(form, origin))
    body.append(_iframe_html(iframe))
    return "<!doctype html><html><head>%s</head><body>%s</body></html>" % ("".join(head), "".join(body))


# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------
@dataclass
class Cond:
    cid: str
    group: str
    label: str
    url: str
    targets: tuple = ()
    reference: str = ""
    repeats: int = 1


def url_of_len(base, n):
    pad = n - len(base) - 1
    if pad < 0:
        raise ValueError("base URL too long for requested length %d" % n)
    u = base + "/" + "a" * pad
    assert len(u) == n
    return u


def build_conditions(port, alt_port, port80_ok, skip_timeout):
    B = "http://127.0.0.1:%d" % port
    conds = []

    def r1(cid, label, url, targets=(), repeats=1):
        conds.append(Cond(cid, "R1", label, url, tuple(targets), "R1_BASE", repeats))

    r1("R1_BASE", "baseline URL, benign page", B + "/", repeats=3)
    for n in (53, 54, 75, 76, 150):
        r1("R1_LEN_%d" % n, "URL padded to %d chars (path)" % n, url_of_len(B, n), ["URL_Length"])
    r1("R1_QUERY_SHORT", "short query string (control)", B + "/?a=1")
    q = B + "/?q="
    r1("R1_QUERY_LONG", "query string padded to 100 chars", q + "a" * (100 - len(q)), ["URL_Length"])
    r1("R1_PATH_DEEP", "deep path, still short (control)", B + "/a/b/c/d/e")
    r1("R1_PATH_KEYWORDS", "login/verify keywords in path (control)", B + "/login/verify-id")
    r1("R1_AT_PATH", "'@' inside path", B + "/a@b", ["having_At_Symbol"])
    r1("R1_AT_USERINFO", "'@' as user-info before host", "http://user@127.0.0.1:%d/" % port,
       ["having_At_Symbol"])
    r1("R1_DSLASH_ROOT", "'//' directly after host", B + "//", ["double_slash_redirecting"])
    r1("R1_DSLASH_MID", "'//' inside path", B + "/a//b", ["double_slash_redirecting"])
    r1("R1_DSLASH_LEAD", "leading '//' plus inner '//'", B + "//a//b", ["double_slash_redirecting"])
    r1("R1_HOST_LOCALHOST", "hostname 'localhost' instead of IP literal", "http://localhost:%d/" % port,
       ["having_IP_Address"])
    r1("R1_PORT_ALT", "different non-default port", "http://127.0.0.1:%d/" % alt_port, ["port"])
    if port80_ok:
        r1("R1_PORT_80", "default port 80 (no port in URL)", "http://127.0.0.1/", ["port"])

    idx = [0]

    def r3(cid, label, targets, reference="R3_BASE", repeats=1, **kw):
        idx[0] += 1
        path = "/r3/%02d" % idx[0]
        PAGES[path] = build_page(B, **kw)
        conds.append(Cond(cid, "R3", label, B + path, tuple(targets), reference, repeats))

    r3("R3_BASE", "baseline benign page (all internal, same-origin form, no iframe)", [], repeats=3)
    for k in (2, 4, 7, 10):
        r3("R3_ANCHOR_EXT_%d" % k, "%d/10 anchors point to external host" % k, ["URL_of_Anchor"], anchors_ext=k)
    for k in (4, 10):
        r3("R3_ANCHOR_HASH_%d" % k, "%d/10 anchors are '#'" % k, ["URL_of_Anchor"], anchors_hash=k)
    for k in (2, 4, 7, 10):
        r3("R3_IMG_EXT_%d" % k, "%d/10 <img> sources external" % k, ["Request_URL"], imgs_ext=k)
    for k in (1, 5, 9):
        r3("R3_LINK_EXT_%d" % k, "%d/10 <link> hrefs external" % k, ["Links_in_tags"], links_ext=k)
    r3("R3_SCRIPT_EXT_10", "10 external <script src> added", ["Request_URL", "Links_in_tags"], scripts_ext=10)
    for kind, tgt in (("none", ["SFH"]), ("same_abs", ["SFH"]), ("noaction", ["SFH"]), ("empty", ["SFH"]),
                      ("blank", ["SFH"]), ("ext", ["SFH"]), ("mailto", ["Submitting_to_email"]),
                      ("two_second_ext", ["SFH"])):
        r3("R3_FORM_%s" % kind.upper(), "form variant: %s" % kind, tgt, form=kind)
    for kind in ("visible", "hidden", "external"):
        r3("R3_IFRAME_%s" % kind.upper(), "iframe variant: %s" % kind, ["Iframe"], iframe=kind)

    # cumulative "evasive" path: start all-bad, fix one family at a time
    bad = dict(anchors_ext=10, imgs_ext=10, links_ext=10, form="ext", iframe="hidden")
    r3("R3_PATH_0", "all content families phishing-like", [], reference="R3_PATH_0", **bad)
    steps = [("R3_PATH_1", "+ anchors made internal", ["URL_of_Anchor"], dict(anchors_ext=0)),
             ("R3_PATH_2", "+ images made internal", ["Request_URL"], dict(imgs_ext=0)),
             ("R3_PATH_3", "+ <link> tags made internal", ["Links_in_tags"], dict(links_ext=0)),
             ("R3_PATH_4", "+ form made same-origin", ["SFH"], dict(form="same")),
             ("R3_PATH_5", "+ iframe removed", ["Iframe"], dict(iframe=None))]
    cur, cum_targets = dict(bad), []
    for cid, label, tgt, change in steps:
        cur.update(change)
        cum_targets = cum_targets + tgt  # cumulative: every family fixed so far
        r3(cid, label, list(cum_targets), reference="R3_PATH_0", **dict(cur))
    PAGES["/r3/inner"] = build_page(B, anchors_ext=10, form="ext")  # iframe content (never fetched by extractor)

    def rob(cid, label, url):
        conds.append(Cond(cid, "ROB", label, url, (), "R3_BASE", 1))

    rob("ROB_HTTP_403", "HTTP 403 with minimal body", B + "/err/403")
    rob("ROB_HTTP_404", "HTTP 404 with minimal body", B + "/err/404")
    rob("ROB_HTTP_500", "HTTP 500 with minimal body", B + "/err/500")
    rob("ROB_EMPTY_200", "HTTP 200, empty body", B + "/err/empty")
    rob("ROB_NONHTML_200", "HTTP 200, text/plain body", B + "/err/nonhtml")
    rob("ROB_REDIRECT_2", "2 redirects to benign page", B + "/err/redir/2")
    rob("ROB_REDIRECT_4", "4 redirects to benign page", B + "/err/redir/4")
    if not skip_timeout:
        rob("ROB_TIMEOUT", "server slower than extractor timeout", B + "/err/slow")
    rob("ROB_CONN_REFUSED", "nothing listening on port", "http://127.0.0.1:%d/r3/01" % free_port())
    return conds


# --------------------------------------------------------------------------
# Isolation + recording (runtime only; source files untouched)
# --------------------------------------------------------------------------
def _is_local_host(host):
    if host in (None, "", "localhost"):
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


BLOCK_COUNTS = {"socket_connect": 0, "name_lookup": 0, "whois_calls": 0, "dns_calls": 0}


class Recorder:
    def __init__(self):
        self.reset()

    def reset(self):
        self.fetch = {}
        self.substeps = {}


REC = Recorder()


@contextlib.contextmanager
def isolation(instrument=True):
    orig_connect, orig_gai = socket.socket.connect, socket.getaddrinfo
    orig_whois, orig_fetch, orig_safe = fe._whois_lookup, fe._fetch, fe._safe
    orig_resolve = _dns_resolver.resolve if _dns_resolver else None

    def guarded_connect(self, address):
        if isinstance(address, tuple) and not _is_local_host(address[0]):
            BLOCK_COUNTS["socket_connect"] += 1
            raise ExternalAccessBlocked("blocked non-loopback connect")
        return orig_connect(self, address)

    def guarded_gai(host, *a, **k):
        if not _is_local_host(host):
            BLOCK_COUNTS["name_lookup"] += 1
            raise ExternalAccessBlocked("blocked non-loopback name lookup")
        return orig_gai(host, *a, **k)

    def blocked_whois(*a, **k):
        BLOCK_COUNTS["whois_calls"] += 1
        raise LocalhostLookupBlocked("WHOIS lookup disabled")

    def blocked_dns(*a, **k):
        BLOCK_COUNTS["dns_calls"] += 1
        raise LocalhostLookupBlocked("DNS lookup disabled")

    def fetch_probe(url):
        t0 = time.perf_counter()
        try:
            resp = orig_fetch(url)
        except Exception as e:
            REC.fetch = {"ok": False, "exc": type(e).__name__,
                         "elapsed": round(time.perf_counter() - t0, 3)}
            raise
        REC.fetch = {"ok": True, "status": resp.status_code, "redirects": len(resp.history),
                     "content_type": resp.headers.get("Content-Type", ""),
                     "elapsed": round(time.perf_counter() - t0, 3)}
        return resp

    def safe_probe(fn, default):  # identical semantics to fe._safe, plus logging
        try:
            return fn()
        except Exception as e:
            label = next((n for n in fn.__code__.co_names if n.startswith("f_") or n == "_fetch"), "unknown")
            REC.substeps[label[2:] if label.startswith("f_") else label] = type(e).__name__
            return default

    socket.socket.connect, socket.getaddrinfo = guarded_connect, guarded_gai
    fe._whois_lookup = blocked_whois
    if _dns_resolver:
        _dns_resolver.resolve = blocked_dns
    if instrument:
        fe._fetch, fe._safe = fetch_probe, safe_probe
    try:
        yield
    finally:
        socket.socket.connect, socket.getaddrinfo = orig_connect, orig_gai
        fe._whois_lookup, fe._fetch, fe._safe = orig_whois, orig_fetch, orig_safe
        if _dns_resolver:
            _dns_resolver.resolve = orig_resolve


def extract_one(url, instrument=True):
    REC.reset()
    t0 = time.perf_counter()
    feats, err = None, ""
    with isolation(instrument):
        try:
            feats = fe.extract_features(url)
        except Exception as e:
            err = type(e).__name__
    return feats, dict(REC.fetch), dict(REC.substeps), err, round(time.perf_counter() - t0, 3)


def classify(feats, fetch, err):
    if err or feats is None:
        return "extractor_exception"
    if set(feats) != set(config.ALL_FEATURES):
        return "feature_schema_mismatch"
    if not fetch.get("ok"):
        return "fetch_failed"
    if fetch.get("status", 0) >= 400:
        return "http_error_response"
    return "ok"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="AEPDS localhost R1/R3 manipulation experiment")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--port", type=int, default=8765, help="main local server port")
    ap.add_argument("--repeats", type=int, default=1, help="runs per non-baseline condition (baselines always >= 3)")
    ap.add_argument("--try-port-80", action="store_true", help="also try to bind port 80 (may need admin)")
    ap.add_argument("--skip-timeout", action="store_true", help="skip the slow-server timeout test")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # tldextract: use bundled suffix list, never download one
    try:
        import tldextract
        import tldextract.tldextract as _tldmod
        offline_extractor = tldextract.TLDExtract(suffix_list_urls=())
        tldextract.extract = offline_extractor
        _tldmod.TLD_EXTRACTOR = offline_extractor
    except Exception as e:
        print("WARNING: could not pin tldextract to offline mode: %r" % e)

    # --- model (read-only) -------------------------------------------------
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        model = joblib.load(args.model)
    load_warnings = sorted({w.category.__name__ for w in wlist})
    if list(model.classes_) != [0, 1]:
        sys.exit("Unexpected model classes_: %r" % (model.classes_,))
    names_in = getattr(model, "feature_names_in_", None)
    if names_in is not None and list(names_in) != list(config.ALL_FEATURES):
        sys.exit("Model feature_names_in_ differs from config.ALL_FEATURES - refusing to run.")
    if model.n_features_in_ != len(config.ALL_FEATURES):
        sys.exit("Model expects %d features, config has %d." % (model.n_features_in_, len(config.ALL_FEATURES)))
    print("Model OK: %s, classes %s, %d features (order matches config.ALL_FEATURES)"
          % (type(model).__name__, [int(c) for c in model.classes_], model.n_features_in_))

    # --- servers (loopback only) ---------------------------------------------
    fe_timeout = getattr(fe, "REQUEST_TIMEOUT", 8)
    SLOW_DELAY[0] = fe_timeout + 2
    alt_port = args.port + 1
    servers = [start_server(args.port), start_server(alt_port)]
    port80_ok = False
    if args.try_port_80:
        try:
            servers.append(start_server(80))
            port80_ok = True
        except OSError as e:
            print("Port 80 not available (%s) - R1_PORT_80 skipped." % e)
    B = "http://127.0.0.1:%d" % args.port
    BASE_HTML[0] = build_page(B)
    conds = build_conditions(args.port, alt_port, port80_ok, args.skip_timeout)
    cond_by_id = {c.cid: c for c in conds}
    print("%d conditions prepared (%d R1, %d R3, %d robustness)." % (
        len(conds), sum(c.group == "R1" for c in conds), sum(c.group == "R3" for c in conds),
        sum(c.group == "ROB" for c in conds)))

    # --- instrumentation equivalence check --------------------------------------
    eq_url = cond_by_id["R3_BASE"].url
    f_plain, _, _, e1, _ = extract_one(eq_url, instrument=False)
    f_instr, _, _, e2, _ = extract_one(eq_url, instrument=True)
    equivalent = (f_plain is not None and f_plain == f_instr and not e1 and not e2)
    print("Instrumentation equivalence check:", "PASS" if equivalent else "FAIL")
    if not equivalent:
        sys.exit("Recording wrappers changed extractor output - aborting.")

    # --- run ---------------------------------------------------------------------
    rows, vectors = [], []
    t_start = datetime.now(timezone.utc)
    for cond in conds:
        for attempt in range(1, max(cond.repeats, args.repeats) + 1):
            feats, fetch, subs, err, dt = extract_one(cond.url)
            status = classify(feats, fetch, err)
            blocked = sorted(set(k for k, v in subs.items() if v == BLOCKED) | {"DNSRecord"})
            # DNSRecord catches its own exception and returns -1, so it never reaches _safe();
            # DNS is disabled for every run, hence it is always listed as blocked by design.
            other = sorted("%s:%s" % (k, v) for k, v in subs.items() if v != BLOCKED and k != "_fetch")
            target_exc = any(t in subs for t in cond.targets)
            row = {
                "run_id": len(rows) + 1, "experiment_id": cond.cid, "group": cond.group,
                "condition": cond.label, "reference_id": cond.reference, "attempt": attempt,
                "url_hash": hashlib.sha256(cond.url.encode()).hexdigest()[:16],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "extraction_status": status,
                "http_status": fetch.get("status", ""), "redirects_followed": fetch.get("redirects", ""),
                "fetch_exception": fetch.get("exc", ""), "extractor_exception": err,
                "fetch_elapsed_s": fetch.get("elapsed", ""), "extract_elapsed_s": dt,
                "blocked_by_design_features": ";".join(blocked),
                "other_substep_exceptions": ";".join(other),
                "fetch_fallback_features": ";".join(CONTENT_FEATURES) if status == "fetch_failed" else "",
                "target_features": ";".join(cond.targets),
                "valid_for_manipulation_analysis": bool(
                    cond.group in ("R1", "R3") and status == "ok" and not target_exc),
            }
            if feats is not None and status != "feature_schema_mismatch":
                for name in config.ALL_FEATURES:
                    row["feat_" + name] = feats[name]
                vectors.append((len(rows), [feats[n] for n in config.ALL_FEATURES]))
            rows.append(row)
            print("  %-22s attempt %d  %s" % (cond.cid, attempt, status))
    t_end = datetime.now(timezone.utc)
    for srv in servers:
        srv.shutdown()
        srv.server_close()

    # --- predict (existing model, batch) ---------------------------------------------
    df = pd.DataFrame(rows)
    df["prob_phishing"] = np.nan
    if vectors:
        X = pd.DataFrame([v for _, v in vectors], columns=config.ALL_FEATURES)
        proba = model.predict_proba(X)[:, list(model.classes_).index(1)]
        df.loc[[i for i, _ in vectors], "prob_phishing"] = proba
    df["threshold"] = args.threshold
    df["pred_label"] = np.where(df["prob_phishing"].isna(), np.nan,
                                (df["prob_phishing"] >= args.threshold).astype(float))

    # --- deltas vs reference ------------------------------------------------------------
    feat_cols = ["feat_" + n for n in config.ALL_FEATURES]
    ref_rows = {}
    for cid in df["experiment_id"].unique():
        sub = df[(df["experiment_id"] == cid) & (df["attempt"] == 1)]
        ref_rows[cid] = sub.iloc[0] if len(sub) else None
    extra = {k: [] for k in ("ref_prob", "delta_prob", "n_features_changed", "features_changed",
                             "target_feature_changed", "offtarget_features_changed", "pred_flip", "outcome")}
    for _, r in df.iterrows():
        ref = ref_rows.get(r["reference_id"])
        usable = (ref is not None and ref["extraction_status"] != "extractor_exception"
                  and not pd.isna(r.get("feat_URL_Length", np.nan)) and not pd.isna(ref.get("feat_URL_Length", np.nan)))
        changed, tgt = [], set(filter(None, r["target_features"].split(";")))
        if usable:
            changed = [n for n in config.ALL_FEATURES if r["feat_" + n] != ref["feat_" + n]]
        is_ref = r["experiment_id"] == r["reference_id"]
        extra["ref_prob"].append(ref["prob_phishing"] if usable else np.nan)
        extra["delta_prob"].append(r["prob_phishing"] - ref["prob_phishing"] if usable else np.nan)
        extra["n_features_changed"].append(len(changed) if usable else np.nan)
        extra["features_changed"].append(";".join("%s:%d->%d" % (n, ref["feat_" + n], r["feat_" + n])
                                                  for n in changed) if usable else "")
        extra["target_feature_changed"].append((bool(tgt & set(changed)) if tgt else "") if usable else "")
        extra["offtarget_features_changed"].append(";".join(n for n in changed if n not in tgt) if usable else "")
        flip = ""
        if usable and not pd.isna(r["pred_label"]) and not pd.isna(ref["pred_label"]):
            flip = int(r["pred_label"]) != int(ref["pred_label"])
        extra["pred_flip"].append(flip)
        if r["group"] == "ROB":
            out = "robustness_test_not_manipulation"
        elif r["attempt"] > 1:
            out = "baseline_repeat" if is_ref else "repeat_run"
        elif is_ref:
            out = "reference"
        elif not r["valid_for_manipulation_analysis"]:
            out = "excluded_extraction_failure"
        elif len(changed) == 0:
            out = "no_feature_change"
        elif flip is True or flip == 1:
            out = "pred_flipped_to_phishing" if r["pred_label"] == 1 else "pred_flipped_to_legitimate"
        else:
            out = "feature_changed_pred_unchanged"
        extra["outcome"].append(out)
    for k, v in extra.items():
        df[k] = v

    front = ["run_id", "experiment_id", "group", "condition", "reference_id", "attempt", "url_hash",
             "timestamp_utc", "extraction_status", "valid_for_manipulation_analysis", "http_status",
             "redirects_followed", "fetch_exception", "extractor_exception", "fetch_elapsed_s",
             "extract_elapsed_s", "blocked_by_design_features", "other_substep_exceptions",
             "fetch_fallback_features", "target_features", "prob_phishing", "threshold", "pred_label",
             "ref_prob", "delta_prob", "pred_flip", "n_features_changed", "features_changed",
             "target_feature_changed", "offtarget_features_changed", "outcome"]
    df = df[front + [c for c in feat_cols if c in df.columns]]
    df.to_csv(os.path.join(args.out_dir, "all_runs.csv"), index=False)

    # --- extraction failures (kept separate from feature changes) ----------------------------
    fail = df[(df["extraction_status"] != "ok") | (df["other_substep_exceptions"] != "")]
    fail[["run_id", "experiment_id", "group", "attempt", "url_hash", "extraction_status", "http_status",
          "fetch_exception", "extractor_exception", "other_substep_exceptions", "fetch_fallback_features",
          "prob_phishing", "outcome"]].to_csv(os.path.join(args.out_dir, "extraction_failures.csv"), index=False)

    # --- baseline / repeat reproducibility ------------------------------------------------------
    rep = []
    for cid, g in df.groupby("experiment_id", sort=False):
        if len(g) < 2:
            continue
        fv = g[[c for c in feat_cols if c in g.columns]].drop_duplicates()
        rep.append({"experiment_id": cid, "n_attempts": len(g), "feature_vectors_identical": len(fv) == 1,
                    "prob_min": g["prob_phishing"].min(), "prob_max": g["prob_phishing"].max(),
                    "prob_range": g["prob_phishing"].max() - g["prob_phishing"].min(),
                    "pred_labels_identical": g["pred_label"].nunique(dropna=True) <= 1})
    pd.DataFrame(rep).to_csv(os.path.join(args.out_dir, "baseline_repeatability.csv"), index=False)

    # --- per-condition summary (attempt 1) --------------------------------------------------------
    summ = df[df["attempt"] == 1].drop(columns=[c for c in feat_cols if c in df.columns])
    summ.to_csv(os.path.join(args.out_dir, "condition_summary.csv"), index=False)

    # --- feature controllability table ---------------------------------------------------------------
    valid = df[(df["valid_for_manipulation_analysis"]) & (df["attempt"] == 1)
               & (df["experiment_id"] != df["reference_id"])
               & (~df["experiment_id"].str.startswith("R3_PATH_"))]  # cumulative path analysed separately
    ctab = []
    for n in config.ALL_FEATURES:
        targeting = valid[valid["target_features"].apply(lambda s: n in s.split(";"))]
        n_tchg = int(sum(any(x.split(":")[0] == n for x in fc.split(";") if x)
                         for fc in targeting["features_changed"].fillna("")))
        offt = int(sum(n in set(filter(None, o.split(";"))) for o in valid["offtarget_features_changed"].fillna("")))
        vals = sorted(df[df["valid_for_manipulation_analysis"]]["feat_" + n].dropna().unique().tolist())
        ctab.append({"feature": n, "status": FEATURE_STATUS.get(n, "tested"),
                     "conditions_targeting": len(targeting), "target_changed_in": n_tchg,
                     "offtarget_changed_in": offt, "values_observed": ";".join(str(int(v)) for v in vals),
                     "controlled_in_localhost": n_tchg > 0})
    pd.DataFrame(ctab).to_csv(os.path.join(args.out_dir, "feature_controllability.csv"), index=False)

    # --- metadata + limitations --------------------------------------------------------------------------
    import sklearn, requests, bs4
    meta = {
        "script": "src/realistic_manipulation.py", "started_utc": t_start.isoformat(timespec="seconds"),
        "finished_utc": t_end.isoformat(timespec="seconds"), "python": sys.version, "platform": platform.platform(),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "requests": requests.__version__,
                     "beautifulsoup4": bs4.__version__,
                     "xgboost": getattr(sys.modules.get("xgboost"), "__version__", "")},
        "model": {"path": os.path.relpath(args.model, config.ROOT_DIR), "sha256": sha256_file(args.model),
                  "type": type(model).__name__, "classes": [int(c) for c in model.classes_],
                  "n_features": int(model.n_features_in_), "feature_order_matches_config": True,
                  "load_warning_categories": load_warnings},
        "threshold": args.threshold, "positive_class": 1, "phishing_probability": "predict_proba(X)[:, 1]",
        "extractor_request_timeout_s": fe_timeout, "port80_bound": port80_ok,
        "instrumentation_equivalence_check": "PASS",
        "blocked_external_attempts": dict(BLOCK_COUNTS),
        "isolation": ["non-loopback socket connect/getaddrinfo blocked", "fe._whois_lookup disabled",
                      "dns.resolver.resolve disabled", "tldextract offline suffix list", "NO_PROXY for loopback"],
        "counts": {"conditions": len(conds), "runs": len(df),
                   "by_status": df["extraction_status"].value_counts().to_dict(),
                   "by_outcome": df["outcome"].value_counts().to_dict()},
        "limitations": LIMITATIONS,
    }
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    with open(os.path.join(args.out_dir, "LIMITATIONS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join("- " + s for s in LIMITATIONS) + "\n")

    # --- console summary -------------------------------------------------------------------------------------
    show = summ[["experiment_id", "extraction_status", "prob_phishing", "pred_label", "delta_prob",
                 "n_features_changed", "outcome"]].copy()
    show["prob_phishing"] = show["prob_phishing"].round(4)
    show["delta_prob"] = show["delta_prob"].round(4)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_columns", 20):
        print("\n" + show.to_string(index=False))
    print("\nBaseline repeatability:")
    print(pd.DataFrame(rep).to_string(index=False))
    print("\nOutputs written to:", args.out_dir)
    print("REMINDER: localhost results do not prove real-world attack feasibility; DNS/WHOIS/SSL were not tested.")


if __name__ == "__main__":
    main()
