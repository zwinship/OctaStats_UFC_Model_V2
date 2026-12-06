"""Temporary read-only diagnostic: dump UFCStats page structure."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bs4 import BeautifulSoup
from ufcstats_browser import fetch_html, SEL_EVENT_LIST, SEL_EVENT_PAGE

def show(t): print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70, flush=True)

for url in ["http://www.ufcstats.com/statistics/events/completed?page=all",
            "http://www.ufcstats.com/statistics/events/completed?page=2"]:
    show(url)
    html = fetch_html(url, SEL_EVENT_LIST)
    s = BeautifulSoup(html or "", "lxml")
    rows = s.select("tr.b-statistics__table-row")
    print("rows:", len(rows))
    for a in s.select("ul.b-statistics__paginate a, .b-statistics__paginate a, a[href*='page=']")[:12]:
        print("  page link:", a.get("href"), a.get_text(strip=True))
    print("  last row:", re.sub(r"\s+", " ", rows[-1].get_text(" ", strip=True))[:120] if rows else None)

show("event page")
html = fetch_html("http://www.ufcstats.com/statistics/events/completed", SEL_EVENT_LIST)
s = BeautifulSoup(html, "lxml")
ev = [a.get("href") for a in s.select("i.b-statistics__table-content a")]
print("event hrefs:", ev[:3])
from ufcstats_browser import abs_url
html = fetch_html(abs_url(ev[1]), SEL_EVENT_PAGE)
s = BeautifulSoup(html, "lxml")
rows = s.select("tr.b-fight-details__table-row__hover")
print("hover rows:", len(rows))
for r in rows[:2]:
    print("  row attrs:", {k: v for k, v in r.attrs.items()})
    print("  row html:", re.sub(r"\s+", " ", str(r))[:1500])
print("all fight-details links:", sorted({a.get("href") for a in s.select("a[href*='fight-details']")})[:5])
print("onclick samples:", [r.get("onclick") for r in rows[:3]])
