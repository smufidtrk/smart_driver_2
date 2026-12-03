"""Audited tests (hidden tag + fully blind, per tag and per scan, plus per-tag blind records) for ONE dataset folder.  python verify_one.py DIR OUT.json [--seeds 5] [--workers 4]"""
import argparse, json, os
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import verify_all as V, verify_tags as T

def run(a):
    k = a[0]
    if k == 'hidden': return V.hidden(*a[1:])
    if k == 'blind': return V.blind(*a[1:])
    return dict(kind='tags', recs=T.job(a[1:]))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    jobs = [('hidden', a.dir, six, s) for six in (False, True) for s in range(a.seeds)] + [('blind', a.dir, six, h, s) for six in (False, True) for h in range(3) for s in range(a.seeds)] + [('tags', a.dir, h, s) for h in range(3) for s in range(a.seeds)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(run, jobs))
    json.dump(res, open(a.out, 'w')); print('DONE')
