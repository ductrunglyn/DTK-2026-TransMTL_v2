"""Entity linking of the names found in TRAINING articles: exact Vietnamese or English label/alias, most sitelinks first.

    python -m OntoKG.link_wikidata --out data/graph/wikidata_train.json
"""
import argparse
import collections
import json
import os
import pickle
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from transmtl.preprocessing import parse_keywords_field

URL = "https://query.wikidata.org/sparql"
WD = "http://www.wikidata.org/entity/"
PROPS = ["P31", "P279", "P17", "P131", "P30", "P36", "P361", "P463", "P102", "P106", "P54", "P118", "P641", "P27",
         "P127", "P176", "P169", "P35", "P6", "P39", "P108", "P136", "P1344", "P1889"]
UA = os.environ.get("WIKIDATA_CONTACT") or "ontology-linking-script/1.0"
DELAY = 0.5 if os.environ.get("WIKIDATA_CONTACT") else 6.5


def nfc(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).replace("_", " ").split())


def hoi(q):
    data = urllib.parse.urlencode({"query": q, "format": "json"}).encode()
    for lan in range(6):
        t = time.time()
        try:
            r = urllib.request.Request(URL, data=data, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
            ra = json.load(urllib.request.urlopen(r, timeout=90))["results"]["bindings"]
            time.sleep(max(0.0, DELAY - (time.time() - t)))
            return ra
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            cho = int(getattr(e, "headers", None) and e.headers.get("Retry-After") or 0) or 20 * (lan + 1)
            print(f"[wikidata] {type(e).__name__} {getattr(e, 'code', '')}: retry in {cho} s", flush=True)
            time.sleep(cho)
    return None


def lo(ds, n, ham, luu, ten):
    t0 = time.time()
    con = [x for x in ds if x not in luu]
    khoi = [con[i:i + n] for i in range(0, len(con), n)]
    hang = collections.deque(khoi)
    dem = 0
    while hang:
        b = hang.popleft()
        r = ham(b)
        if r is None:
            if len(b) < 20:
                raise SystemExit(f"{ten}: Wikidata does not answer; run again to continue")
            hang.extendleft([b[len(b) // 2:], b[:len(b) // 2]])
            continue
        luu.update({x: r.get(x, []) for x in b})
        dem += 1
        if dem % 20 == 0:
            print(f"[{ten}] {dem} requests, {len(hang)} left | {time.time() - t0:.0f} s", flush=True)
            yield
    yield


def tim_ten(b):
    v = " ".join(f"{json.dumps(x, ensure_ascii=False)}@{l}" for x in b for l in ("vi", "en"))
    r = hoi(f"SELECT ?l ?s ?n WHERE {{ VALUES ?l {{ {v} }} {{ ?s rdfs:label ?l }} UNION {{ ?s skos:altLabel ?l }} "
            f"?s wikibase:sitelinks ?n . FILTER(?n >= 2) FILTER(STRSTARTS(STR(?s), '{WD}Q')) }}")
    if r is None:
        return None
    ra = collections.defaultdict(dict)
    for x in r:
        q = x["s"]["value"][len(WD):]
        ra[x["l"]["value"]][q] = int(x["n"]["value"])
    return {k: sorted(v.items(), key=lambda z: (-z[1], z[0]))[:5] for k, v in ra.items()}


def tim_quan_he(b):
    r = hoi(f"SELECT ?s ?p ?o WHERE {{ VALUES ?s {{ {' '.join('wd:' + x for x in b)} }} "
            f"VALUES ?p {{ {' '.join('wdt:' + p for p in PROPS)} }} ?s ?p ?o . FILTER(ISIRI(?o)) }}")
    if r is None:
        return None
    ra = collections.defaultdict(list)
    for x in r:
        ra[x["s"]["value"][len(WD):]].append((x["p"]["value"].rsplit("/", 1)[1], x["o"]["value"].rsplit("/", 1)[1]))
    return ra


def tim_nhan(b):
    r = hoi(f"SELECT ?s ?l ?k WHERE {{ VALUES ?s {{ {' '.join('wd:' + x for x in b)} }} "
            f"{{ ?s rdfs:label ?l . BIND(0 AS ?k) }} UNION {{ ?s skos:altLabel ?l . BIND(1 AS ?k) }} FILTER(LANG(?l) IN ('vi','en')) }}")
    if r is None:
        return None
    ra = collections.defaultdict(list)
    for x in r:
        ra[x["s"]["value"][len(WD):]].append((x["l"]["value"], x["l"]["xml:lang"], int(x["k"]["value"])))
    return ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/split")
    ap.add_argument("--entities", default="data/graph/entities.pkl")
    ap.add_argument("--out", default="data/graph/wikidata_train.json")
    ap.add_argument("--min-docs", type=int, default=3)
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.split_dir, "train.csv"), usecols=["article_id", "cleaned_keywords"])
    e = pickle.load(open(a.entities, "rb"))
    c = collections.Counter(s for i in d.article_id.astype(str) for s in {nfc(x) for x, _ in e[i]})
    k = collections.Counter(s for v in d.cleaned_keywords for s in {nfc(x) for x in parse_keywords_field(v)})
    ten = sorted({s for s, n in c.items() if n >= a.min_docs} | {s for s, n in k.items() if n >= 2})
    ten = [s for s in ten if 2 <= len(s) <= 60 and not any(ch in s for ch in '"\\{}')]
    kq = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {"ten": {}, "quan_he": {}, "nhan": {}}
    print(f"{len(ten)} names", flush=True)

    def ghi():
        json.dump(kq, open(a.out + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(a.out + ".tmp", a.out)

    for _ in lo(ten, 150, tim_ten, kq["ten"], "names"):
        ghi()
    q = sorted({x[0] for v in kq["ten"].values() for x in v[:3]})
    print(f"{sum(bool(v) for v in kq['ten'].values())}/{len(ten)} names found | {len(q)} items", flush=True)
    for _ in lo(q, 300, tim_quan_he, kq["quan_he"], "relations"):
        ghi()
    dich = collections.Counter(o for v in kq["quan_he"].values() for _, o in v)
    q2 = sorted(set(q) | {o for o, n in dich.items() if n >= 2 and o.startswith("Q")})
    for _ in lo(q2, 300, tim_nhan, kq["nhan"], "labels"):
        ghi()
    lop = sorted({o for v in kq["quan_he"].values() for p, o in v if p in ("P31", "P279", "P106")} - set(q))
    for _ in lo(lop, 300, tim_quan_he, kq["quan_he"], "class hierarchy"):
        ghi()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
