"""Download the survey population from OpenAlex, define the open-access frame and the screening order.

Usage:
    python survey/build_frame.py download   # query OpenAlex, write population.json (not committed)
    python survey/build_frame.py frame      # write population.csv, frame.csv (screening order)

The population changes as OpenAlex is updated. The copy used in the paper was downloaded on
2026-12-20 and is frozen in population.csv and frame.csv (see PROTOCOL.md, Amendment 1).
"""
import csv
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
QUERY = ('title_and_abstract.search:("wind speed" OR "wind power") AND (forecasting OR prediction) '
         'AND ("short-term" OR "ultra-short-term" OR "very short-term"),'
         'publication_year:2021-2025,type:article')
FIELDS = ('id,doi,title,publication_year,language,primary_location,best_oa_location,locations,'
          'open_access,abstract_inverted_index,cited_by_count')
SEED = 20261220
DIRECT_HOSTS = {'www.mdpi.com', 'www.frontiersin.org', 'wes.copernicus.org',
                'ieeexplore.ieee.org', 'arxiv.org', 'export.arxiv.org'}
DIRECT_PREFIXES = ('10.3390/', '10.3389/', '10.5194/')       # MDPI, Frontiers, Copernicus
ELSEVIER_PREFIX = '10.1016/'


def download():
    works, page = [], 1
    while True:
        url = 'https://api.openalex.org/works?' + urllib.parse.urlencode(
            {'filter': QUERY, 'per-page': 200, 'page': page, 'select': FIELDS})
        batch = json.load(urllib.request.urlopen(url, timeout=90))['results']
        if not batch:
            break
        works += batch
        page += 1
        time.sleep(1)
    json.dump(works, open(os.path.join(HERE, 'population.json'), 'w'))
    print(len(works), 'records')


def doi_of(w):
    return (w.get('doi') or '').replace('https://doi.org/', '')


def route(w):
    """How the full text can be retrieved: 'direct', 'elsevier-api' or 'none'."""
    if not w['open_access']['is_oa']:
        return 'none'
    for loc in w.get('locations') or []:
        url = loc.get('pdf_url') or ''
        if loc.get('is_oa') and urllib.parse.urlparse(url).netloc in DIRECT_HOSTS:
            return 'direct'
    if doi_of(w).startswith(DIRECT_PREFIXES):
        return 'direct'
    if doi_of(w).startswith(ELSEVIER_PREFIX):
        return 'elsevier-api'
    return 'none'


def publisher(w):
    src = (w.get('primary_location') or {}).get('source') or {}
    return src.get('host_organization_name') or ''


def frame():
    works = json.load(open(os.path.join(HERE, 'population.json')))
    works.sort(key=lambda w: w['id'])
    with open(os.path.join(HERE, 'population.csv'), 'w', newline='') as f:
        c = csv.writer(f)
        c.writerow(['openalex', 'doi', 'year', 'journal', 'publisher', 'open_access', 'route', 'title'])
        for w in works:
            src = (w.get('primary_location') or {}).get('source') or {}
            c.writerow([w['id'].split('/')[-1], doi_of(w), w['publication_year'], src.get('display_name') or '',
                        publisher(w), w['open_access']['is_oa'], route(w), w['title']])
    in_frame = sorted(w['id'] for w in works if route(w) != 'none')
    random.Random(SEED).shuffle(in_frame)
    by_id = {w['id']: w for w in works}
    with open(os.path.join(HERE, 'frame.csv'), 'w', newline='') as f:
        c = csv.writer(f)
        c.writerow(['order', 'openalex', 'doi', 'route', 'publisher', 'title'])
        for k, i in enumerate(in_frame, 1):
            w = by_id[i]
            c.writerow([k, i.split('/')[-1], doi_of(w), route(w), publisher(w), w['title']])
    print(len(works), 'records;', len(in_frame), 'in the open-access frame')


if __name__ == '__main__':
    {'download': download, 'frame': frame}[sys.argv[1]]()
