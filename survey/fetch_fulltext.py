"""Download the open-access full texts of included studies into survey/fulltext/ (not committed).

Usage: python survey/fetch_fulltext.py
Reads screening.csv; fetches every included record not yet downloaded. 'direct' records come
from the publisher's own open-access download; 'elsevier-api' records need an Elsevier API key
(the request header is added by the session's network proxy, so no key is stored here).
"""
import csv
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'fulltext')
UA = 'Mozilla/5.0 (literature survey; open-access full text)'
DIRECT_HOSTS = {'www.mdpi.com', 'www.frontiersin.org', 'wes.copernicus.org',
                'ieeexplore.ieee.org', 'arxiv.org', 'export.arxiv.org'}


def curl(url, path, accept=None):
    cmd = ['curl', '-sL', '-A', UA, '--max-time', '90', '-o', path, '-w', '%{http_code} %{content_type}']
    if accept:
        cmd += ['-H', f'Accept: {accept}']
    return subprocess.run(cmd + [url], capture_output=True, text=True).stdout


def crossref_url(doi):
    for attempt in range(5):
        try:
            msg = json.load(urllib.request.urlopen(f'https://api.crossref.org/works/{doi}', timeout=60))['message']
            return msg['resource']['primary']['URL']
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError('Crossref rate limit')


def candidates(work, doi):
    urls = [loc['pdf_url'] for loc in work.get('locations') or []
            if loc.get('is_oa') and loc.get('pdf_url')
            and urllib.parse.urlparse(loc['pdf_url']).netloc in DIRECT_HOSTS]
    yield from urls
    if doi.startswith('10.3390/'):
        yield crossref_url(doi).rstrip('/') + '/pdf'
    if doi.startswith('10.3389/'):
        yield f'https://www.frontiersin.org/articles/{doi}/pdf'
    if doi.startswith('10.5194/'):
        page = crossref_url(doi).rstrip('/')
        yield page + '/' + doi.split('/')[1] + '.pdf'


def main():
    os.makedirs(OUT, exist_ok=True)
    works = {w['id'].split('/')[-1]: w for w in json.load(open(os.path.join(HERE, 'population.json')))}
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, 'screening.csv'))) if r['decision'] == 'include']
    for r in rows:
        stem = os.path.join(OUT, r['order'])
        if os.path.exists(stem + '.txt'):
            continue
        doi = r['doi']
        if r['route'] == 'elsevier-api':
            status = curl(f'https://api.elsevier.com/content/article/doi/{doi}?httpAccept=text/plain',
                          stem + '.txt', accept='text/plain')
            ok = status.startswith('200') and os.path.getsize(stem + '.txt') > 5000
            if not ok and os.path.exists(stem + '.txt'):
                os.remove(stem + '.txt')
            print(r['order'], doi, 'elsevier', status)
            continue
        for url in candidates(works[r['openalex']], doi):
            time.sleep(1)
            status = curl(url, stem + '.pdf')
            if status.startswith('200') and 'pdf' in status:
                subprocess.run(['pdftotext', '-q', stem + '.pdf', stem + '.txt'])
                print(r['order'], doi, 'ok')
                break
        else:
            print(r['order'], doi, 'FAILED')


if __name__ == '__main__':
    main()
