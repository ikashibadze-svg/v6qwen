"""Summarize paired comparisons and save all individual timings as compact CSV."""
import csv
import json
import random
import statistics as stats
from pathlib import Path

def summarize(rows):
    times={(r['mode'],r['i'],r['rep']):r['ms'] for r in rows}
    assert len(times)==len(rows)
    for mode in sorted({r['mode'] for r in rows}):
        group=[r for r in rows if r['mode']==mode]
        g=[r for r in group if r['rep']==0]
        assert all(r['id']==next(a['id'] for a in g if a['i']==r['i']) for r in group)
        pairs=[(sum(times['full',r['i'],r['rep']] for r in group if r['i']==a['i']),
                sum(r['ms'] for r in group if r['i']==a['i'])) for a in g]
        def ratio(p):
            return sum(x for x,y in p)/sum(y for x,y in p)
        rng=random.Random(21)
        b=sorted(ratio(rng.choices(pairs,k=len(pairs))) for _ in range(3000))
        print(mode, 'matches',sum(a['id']==a['ref'] for a in g), '/',len(g),
              'exits',sum(a['depth']<12 for a in g),'fallback',sum(a['fallback'] for a in g),
              'ms mean/median',round(stats.mean(a['ms'] for a in group),3),
              round(stats.median(a['ms'] for a in group),3),'ratio,95% interval',
              *[round(x,4) for x in (ratio(pairs),b[75],b[2924])])

if __name__=='__main__':
    for stem in ('measurements','geometry','refined'):
        path=Path(stem+'.json')
        if not path.exists():continue
        rows=json.loads(path.read_text())
        print(stem)
        summarize(rows)
        with open(stem+'.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
