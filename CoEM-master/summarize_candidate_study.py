#!/usr/bin/env python3
"""Summarize candidate-count ablations (no invented results; only finished CSVs)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('candidate_study_results'))
    a=p.parse_args()
    root=a.root
    rows=[]
    seen=set()
    for f in sorted(root.glob('sem*_wl*_exp*/results/*_runs.csv')):
        cfg=f.parent.parent.name
        fields=cfg.replace('sem','').replace('wl','').replace('exp','').split('_')
        for r in csv.DictReader(f.open(newline='',encoding='utf-8')):
            key=(cfg,r['dataset'],r['split_id'])
            if key in seen: continue
            seen.add(key)
            rows.append({'config':cfg,'semantic_topk':fields[0], 'wl_topk':fields[1],
                         'max_explanations':fields[2],**r})
    timings={}
    tf=root/'timings_raw.csv'
    if tf.exists():
        for line in tf.read_text(encoding='utf-8').splitlines():
            parts=line.split(',')
            if len(parts)==7 and parts[-1].isdigit():
                timings[(parts[0],parts[4],parts[5])]=int(parts[-1])
    for r in rows:
        r['elapsed_sec']=timings.get((r['config'],r['dataset'],r['split_id']),'')
    if not rows:
        print(f'[SUMMARY] No completed runs in {root}.')
        return
    keys=['config','dataset','split_id','seed','missing_seed','best_epoch',
          'semantic_topk','wl_topk','max_explanations','val_acc','val_f1','test_acc','test_f1','elapsed_sec']
    dest=root/'candidate_per_split.csv'
    with dest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    groups=defaultdict(list)
    for r in rows: groups[(r['config'],r['dataset'])].append(r)
    cols=['config','dataset','n_splits','test_acc_mean_pct','test_acc_std_pct',
          'test_f1_mean_pct','test_f1_std_pct','elapsed_mean_sec','elapsed_total_sec']
    summaries=[]
    for (cfg,ds), grp in sorted(groups.items()):
        acc=[float(r['test_acc'])*100 for r in grp]
        f1=[float(r['test_f1'])*100 for r in grp]
        sec=[int(r['elapsed_sec']) for r in grp if r['elapsed_sec']!='']
        fmt=lambda x: round(x,4)
        summaries.append({'config':cfg,'dataset':ds,'n_splits':len(grp),
            'test_acc_mean_pct':fmt(mean(acc)),
            'test_acc_std_pct':fmt(stdev(acc) if len(acc)>1 else 0),
            'test_f1_mean_pct':fmt(mean(f1)),
            'test_f1_std_pct':fmt(stdev(f1) if len(f1)>1 else 0),
            'elapsed_mean_sec':fmt(mean(sec)) if sec else '',
            'elapsed_total_sec':sum(sec) if sec else ''})
    with (root/'candidate_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summaries)
    print(f'[SUMMARY] Wrote {dest} and {root / "candidate_summary.csv"}')
    for r in summaries:
        print(f"[{r['dataset']}][{r['config']}] n={r['n_splits']} Acc={r['test_acc_mean_pct']}% F1={r['test_f1_mean_pct']}% mean_sec={r['elapsed_mean_sec']}")

if __name__=='__main__':main()
