"""Print the sentences of a paper's full text that bear on each coding item (aid for manual coding).

Usage: python survey/evidence_digest.py path/to/paper.txt
"""
import re
import sys

CATEGORIES = {
    'MISS': r'missing|\bgaps?\b(?! between)|\bNaN\b|interpolat|imput|outlier|abnormal|anomal|erroneous|'
            r'data cleaning|clean(ed|ing) (the )?data|invalid|duplicate|(removed|deleted|discarded|excluded|eliminated)|'
            r'curtail|downtime|data quality|filled',
    'PERS': r'persisten|\bnaive|na\u00efve|random walk',
    'SPLIT': r'training (set|data|period|sample)|test(ing)? (set|data|period|sample)|validation set|split|'
             r'cross-valid|shuffl|k-fold|divided into',
    'DATA': r'\bobservations\b|\brecords\b|data points|samples\b|every \d+ ?min|\d+[- ]?min(ute)?s?\b|'
            r'(time|temporal|sampling) (resolution|interval|step|frequency)|hourly|daily resolution|github|'
            r'code (is|are|will be) available|publicly available|kaggle|data availability statement|period from|'
            r'(19|20)\d\d (to|\u2013|-) ',
    'INPUT': r'sliding window|time window|look-?back|lag(ged)? (values|variables|features)|'
             r'input (sequence|window|length)|previous \d+',
}
LIMIT = {'MISS': 9, 'PERS': 3, 'SPLIT': 4, 'DATA': 6, 'INPUT': 2}
MODEL_TALK = re.compile(r'gate|hidden state|neuron|forget|vanishing|dropout', re.I)

text = open(sys.argv[1], errors='ignore').read()
text = re.sub(r'-\n(\w)', r'\1', text)
text = re.sub(r'\s+', ' ', text)
refs = [m.start() for m in re.finditer(r'\bReferences\b', text)]
if refs and refs[-1] > len(text) * 0.5:
    text = text[:refs[-1]]
sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
for key, pattern in CATEGORIES.items():
    hits = [s for s in sentences if re.search(pattern, s, re.I) and 25 < len(s) < 900
            and not (key == 'MISS' and MODEL_TALK.search(s))]
    print(f'-- {key} ({len(hits)})')
    for s in hits[:LIMIT[key]]:
        print('   *', s[:280])
