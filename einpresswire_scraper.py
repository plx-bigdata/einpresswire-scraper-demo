#!/usr/bin/env python3
"""
EIN Presswire US Media Directory Scraper.

Crawls all 50 US states (+ DC) from einpresswire.com/world-media-directory,
extracts each outlet's Front Page URL from its detail page, checks the
outlet's robots.txt for scraping permission, and writes both an Excel file
and an incremental CSV mirror (for crash recovery).

Output columns: State | websites | url | allow_scraping

Requires Python 3.10+.

Example:
    python einpresswire_scraper.py --output media_directory.xlsx
    python einpresswire_scraper.py --states alabama --workers 6
"""

import argparse
import csv
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from protego import Protego
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://www.einpresswire.com"
US_DIRECTORY_URL = f"{BASE_URL}/world-media-directory/3/united-states"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
# Used only for robots.txt can_fetch() — short token, since robotparser does
# prefix matching on the User-agent line.
ROBOTS_UA = "EINPresswireDirectoryBot"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("scraper")


@dataclass
class MediaRecord:
    State: str
    websites: str          # outlet name, e.g. "The Auburn Villager"
    url: str               # front page URL, e.g. "https://www.auburnvillager.com/"
    allow_scraping: str    # "Yes" / "No" / "Unknown"


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "HEAD"]),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    return session


def fetch(session: requests.Session, url: str, timeout: int = 20) -> str | None:
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 403:
            log.warning("403 Forbidden: %s", url)
            return None
        if r.status_code == 404:
            log.warning("404 Not Found: %s", url)
            return None
        r.raise_for_status()
        return r.text
    except requests.RequestException as e:
        log.warning("Fetch failed %s -> %s", url, e)
        return None


def get_state_links(session: requests.Session) -> list[tuple[str, str]]:
    """Return (state_name, state_url) for all 50 states + DC."""
    html = fetch(session, US_DIRECTORY_URL)
    if not html:
        raise RuntimeError("Cannot load US directory page")
    soup = BeautifulSoup(html, "html.parser")
    seen: dict[str, str] = {}
    for a in soup.select("a[href*='/world-media-directory/4/']"):
        name = a.get_text(strip=True)
        href = urljoin(BASE_URL, a["href"])
        if name and name not in seen:
            seen[name] = href
    states = list(seen.items())
    log.info("Discovered %d state links", len(states))
    return states


def get_outlets_on_state_page(session: requests.Session, state_url: str) -> list[tuple[str, str]]:
    """
    Return (outlet_name, detail_url) pairs from a state page.
    The anchor text IS the outlet name — no extra request needed for the name.
    """
    html = fetch(session, state_url)
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    seen: dict[str, str] = {}
    for a in soup.select("a[href*='/world-media-directory/detail/']"):
        name = a.get_text(strip=True)
        href = urljoin(BASE_URL, a["href"])
        if not name or not href:
            continue
        # de-dup by detail URL (state page sometimes lists same outlet twice)
        if href in seen.values():
            continue
        seen[name] = href
    return list(seen.items())


def get_front_page_url(session: requests.Session, detail_url: str) -> str | None:
    """Extract 'Front Page URL' value from a media detail page."""
    html = fetch(session, detail_url)
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.select("table tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) >= 2 and "front page url" in cells[0].get_text(strip=True).lower():
            link = cells[1].find("a", href=True)
            if link:
                return link["href"].strip()
            text = cells[1].get_text(strip=True)
            if text.startswith("http"):
                return text
    return None


def check_robots(website_url: str, timeout: int = 15) -> str:
    """
    "Yes"  -> robots.txt explicitly (or by absence) allows / for our UA.
    "No"   -> robots.txt disallows the root for our UA.
    "Unknown" -> robots.txt is unreachable / behind WAF / malformed.

    Uses Protego (Scrapy's robots parser) instead of stdlib urllib.robotparser
    because the stdlib parser mis-handles rules like `Disallow: /?` by
    URL-encoding the `?` away, turning the rule into `Disallow: /` and
    producing false-positive "No" verdicts on legitimate sites.
    """
    try:
        parsed = urlparse(website_url)
        if not parsed.scheme or not parsed.netloc:
            return "Unknown"
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        resp = requests.get(
            robots_url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            allow_redirects=True,
        )
        if resp.status_code == 404:
            return "Yes"  # absence = allowed by convention (RFC 9309)
        if resp.status_code in (401, 403):
            return "Unknown"  # WAF/auth wall — can't determine
        if resp.status_code >= 400:
            return "Unknown"

        rp = Protego.parse(resp.text)
        allowed = rp.can_fetch(website_url, ROBOTS_UA)
        return "Yes" if allowed else "No"
    except requests.RequestException:
        return "Unknown"
    except Exception as e:
        log.debug("robots.txt parse error for %s: %s", website_url, e)
        return "Unknown"


def process_outlet(session: requests.Session, state_name: str,
                   outlet_name: str, detail_url: str) -> MediaRecord | None:
    front = get_front_page_url(session, detail_url)
    if not front:
        # Still emit a row so client can see the outlet exists but had no URL
        return MediaRecord(
            State=state_name, websites=outlet_name, url="", allow_scraping="Unknown"
        )
    allow = check_robots(front)
    return MediaRecord(
        State=state_name, websites=outlet_name, url=front, allow_scraping=allow
    )


def scrape_state(session: requests.Session, state_name: str, state_url: str,
                 workers: int, csv_writer=None) -> list[MediaRecord]:
    log.info("=== %s ===", state_name)
    outlets = get_outlets_on_state_page(session, state_url)
    log.info("%s: %d outlets on page", state_name, len(outlets))

    # Parallel pass — fast happy path
    records: dict[str, MediaRecord] = {}  # keyed by detail_url
    outlet_by_url = dict((url, name) for name, url in outlets)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(process_outlet, session, state_name, name, url): url
            for name, url in outlets
        }
        for fut in as_completed(futures):
            detail_url = futures[fut]
            rec = fut.result()
            if rec:
                records[detail_url] = rec

    # Retry pass — for any outlet whose URL is empty (einpresswire 503 throttle).
    # Sequential, gentle pacing, so we don't trigger the same limit again.
    failed = [u for u, r in records.items() if not r.url]
    if failed:
        log.info("%s: retrying %d failed details sequentially", state_name, len(failed))
        for detail_url in failed:
            time.sleep(1.0)
            name = outlet_by_url[detail_url]
            rec = process_outlet(session, state_name, name, detail_url)
            if rec and rec.url:
                records[detail_url] = rec

    # Emit (in original order)
    ordered = []
    for name, detail_url in outlets:
        if detail_url in records:
            rec = records[detail_url]
            ordered.append(rec)
            if csv_writer:
                csv_writer.writerow(asdict(rec))

    still_failed = sum(1 for r in ordered if not r.url)
    log.info("%s done -> %d rows (%d still missing URL)", state_name, len(ordered), still_failed)
    return ordered


def main():
    parser = argparse.ArgumentParser(description="EIN Presswire US Media Directory Scraper")
    parser.add_argument("--output", "-o", default="us_media_directory.xlsx",
                        help="Output Excel filename")
    parser.add_argument("--csv", default=None,
                        help="Optional incremental CSV path (default: same name as --output but .csv)")
    parser.add_argument("--states", help="Comma-separated state names to limit (optional)")
    parser.add_argument("--workers", type=int, default=6,
                        help="Concurrent workers per state (default 6, be polite)")
    parser.add_argument("--state-delay", type=float, default=1.5,
                        help="Seconds to sleep between states (default 1.5)")
    args = parser.parse_args()

    csv_path = args.csv or os.path.splitext(args.output)[0] + ".csv"

    session = build_session()
    states = get_state_links(session)

    if args.states:
        wanted = {s.strip().lower() for s in args.states.split(",")}
        states = [(n, u) for n, u in states if n.lower() in wanted]
        log.info("Filtered to %d states: %s", len(states), [s[0] for s in states])

    # Open CSV for incremental append (so we never lose progress)
    csv_exists = os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    fieldnames = ["State", "websites", "url", "allow_scraping"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not csv_exists:
        writer.writeheader()
        csv_file.flush()

    all_records: list[MediaRecord] = []
    try:
        for state_name, state_url in states:
            try:
                recs = scrape_state(session, state_name, state_url, args.workers, writer)
                csv_file.flush()
                all_records.extend(recs)
            except Exception as e:
                log.error("State %s failed: %s", state_name, e)
            time.sleep(args.state_delay)
    finally:
        csv_file.close()

    # Always (re)build Excel from the full CSV so resumed runs are correct
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df.to_excel(args.output, index=False)
        log.info("Wrote %d rows to %s (CSV mirror: %s)", len(df), args.output, csv_path)
    else:
        log.error("No data collected.")


if __name__ == "__main__":
    main()
