"""Build the deployable website in site/dist from site/index.html.

usage: python site/build_dist.py https://example.com

Copies the page and its three scripts, adds the page description, link-preview
tags, icon, robots.txt and headers, all pointing at the given address.
"""
import base64
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
SCRIPTS = ("support.js", "abstain-world.js", "abstain-world5.js")
# Pages that need no build step: copied as they are, when they exist.
PAGES = ("explorer.html", "explorer-data.js", "results.html")
# the libraries the page loads, served from the site itself so it does not depend on unpkg;
# the hashes are the ones support.js already checks (three.js is imported without one)
VENDOR = {
    "https://unpkg.com/react@18.3.1/umd/react.production.min.js":
        ("react.production.min.js", "sha384-DGyLxAyjq0f9SPpVevD6IgztCFlnMF6oW/XQGmfe+IsZ8TqEiDrcHkMLKI6fiB/Z"),
    "https://unpkg.com/react-dom@18.3.1/umd/react-dom.production.min.js":
        ("react-dom.production.min.js", "sha384-gTGxhz21lVGYNMcdJOyq01Edg0jhn/c22nsx0kyqP0TxaV5WVdsSH1fSDUf5YJj1"),
    "https://unpkg.com/@babel/standalone@7.29.0/babel.min.js":
        ("babel.min.js", "sha384-m08KidiNqLdpJqLq95G/LEi8Qvjl/xUYll3QILypMoQ65QorJ9Lvtp2RXYGBFj1y"),
    "https://unpkg.com/three@0.160.0/build/three.module.js": ("three.module.js", None),
}

TITLE = "abstain · Certain, or silent"
DESCRIPTION = (
    "abstain makes a small local language model refuse the questions it is likely to get wrong, "
    "with a tested bound on how often the answers it gives are wrong. Under a 5% promise it answered "
    "84.6% of 7,029 new passage questions, 4.2% of them wrong."
)
FAVICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#1d1c3f"/>'
    '<circle cx="32" cy="32" r="15" fill="none" stroke="#f4f0f8" stroke-width="4"/></svg>'
)
HEADERS = """/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
/*.js
  Cache-Control: public, max-age=3600
"""


def head(site: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{TITLE}</title>
<meta name="description" content="{DESCRIPTION}">
<meta name="theme-color" content="#1d1c3f">
<link rel="icon" href="./favicon.svg" type="image/svg+xml">
<link rel="canonical" href="{site}/">
<meta property="og:type" content="website">
<meta property="og:site_name" content="abstain">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESCRIPTION}">
<meta property="og:url" content="{site}/">
<meta property="og:image" content="{site}/og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<script src="./support.js"></script>
</head>
<body>
<noscript><p style="font-family:system-ui,sans-serif;color:#fff;padding:24px">abstain's site is a 3D scroll journey and needs JavaScript.</p></noscript>
"""


def vendor_file(url: str, name: str, sri: str | None) -> Path:
    """Fetch a library once into site/vendor and check it against its integrity hash."""
    path = HERE / "vendor" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    if sri:
        digest = "sha384-" + base64.b64encode(hashlib.sha384(path.read_bytes()).digest()).decode()
        if digest != sri:
            path.unlink()
            sys.exit(f"{name} does not match its integrity hash; deleted, run again")
    return path


def local(text: str) -> str:
    for url, (name, _) in VENDOR.items():
        text = text.replace(url, f"./vendor/{name}")
    return text


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
        sys.exit("usage: python site/build_dist.py https://your-domain")
    site = sys.argv[1].rstrip("/")
    page = (HERE / "index.html").read_text(encoding="utf-8")
    body = page[page.index("<x-dc>"):]
    DIST.mkdir(exist_ok=True)
    (DIST / "vendor").mkdir(exist_ok=True)
    for url, (name, sri) in VENDOR.items():
        shutil.copy2(vendor_file(url, name, sri), DIST / "vendor" / name)
    (DIST / "index.html").write_text(local(head(site) + body), encoding="utf-8")
    for name in SCRIPTS:
        (DIST / name).write_text(local((HERE / name).read_text(encoding="utf-8")), encoding="utf-8")
    assert not any("unpkg.com" in (DIST / n).read_text(encoding="utf-8") for n in ("index.html", *SCRIPTS))
    for name in PAGES:
        if (HERE / name).exists():
            shutil.copy2(HERE / name, DIST / name)
    og = HERE / "og.png"
    if og.exists():
        shutil.copy2(og, DIST / "og.png")
    (DIST / "favicon.svg").write_text(FAVICON, encoding="utf-8")
    (DIST / "robots.txt").write_text("User-agent: *\nAllow: /\n", encoding="utf-8")
    (DIST / "_headers").write_text(HEADERS, encoding="utf-8")
    print(f"built {DIST} for {site}: " + ", ".join(sorted(p.name for p in DIST.iterdir())))


if __name__ == "__main__":
    main()
