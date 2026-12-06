"""Temporary read-only diagnostic: live self-tests after the UFCStats changes."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = ["x", "--test"]

def load(f, n):
    spec = importlib.util.spec_from_file_location(n, os.path.join(HERE, f))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

m02 = load("02_scrape_weekly_update.py", "m02")
m02.run_test()
events = m02.list_completed_events(since=None)
print(f"\nFull paginated history: {len(events)} completed events, oldest {events[-1]['date']:%Y-%m-%d} {events[-1]['name']}")
# all fights on last night's card parse with full-fight totals
ev = events[0]
urls = m02.get_fight_urls_from_event(ev["url"])
print(f"\n{ev['name']}: {len(urls)} fight URLs, e.g. {urls[:2]}")
for u in urls[:4]:
    for r in m02.H01.parse_fight_page(u, ev["name"], ev["date"].strftime("%Y-%m-%d"), ev["location"]):
        print(f"  {r['fighter']:24s} won={r['won']} sig={r['sig_str_landed']}/{r['sig_str_att']} ctrl={r['ctrl_seconds']} "
              f"method={r['method']!r} fmt={r['time_format']!r} url={r['fighter_url']}")
m05 = load("05_scrape_results.py", "m05")
m05.run_test()
# rerun
