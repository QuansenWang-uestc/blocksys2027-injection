import json, sys, urllib.parse, urllib.request
for t in sys.argv[1:]:
    url = 'https://api.crossref.org/works?rows=2&select=DOI,title,container-title,published&query.bibliographic=' + urllib.parse.quote(t)
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'bib-builder/1.0'}), timeout=20))
        for it in d['message']['items'][:2]:
            print(it['DOI'], '|', (it.get('title') or [''])[0][:90], '|', (it.get('container-title') or [''])[0][:50], '|', it.get('published', {}).get('date-parts'))
    except Exception as e:
        print('ERR', t, e)
    print()
