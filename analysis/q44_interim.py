"""Interim q44 table (2026-11-09): official 3D R40 moderate AP of every finished q44 student, from each run's log_eval,
plus the LOADCHECK line, arm mean/sd and exact one-sided permutation tests of each KD arm vs released FT (primary), vs
kd0_rel and vs AD-L-JEPA theirenv (s1-8). Stdlib only. Usage (devbox): python3 q44_interim.py ; writes deep/q44_interim.json"""
import glob, itertools, json, re, statistics as st
R = '/mnt/sda1/up2093'; V = R + '/adljepa-variant/output/kitti_models'
HD = ['Car AP_R40@0.70, 0.70, 0.70', 'Pedestrian AP_R40@0.50, 0.50, 0.50', 'Cyclist AP_R40@0.50, 0.50, 0.50']
def official(d):
    f = sorted(glob.glob(d + '/log_eval_*.txt'))
    if not f: return None
    t = open(f[-1], errors='ignore').read()
    return [float(re.search(r'3d   AP:[\d.]+, ([\d.]+)', t[t.rfind(h):]).group(1)) for h in HD]
def loadcheck(arm, tag):
    f = sorted(glob.glob('%s/second_%s/%s/log_train_*.txt' % (V, arm, tag)))
    if not f: return None
    m = re.search(r'==> Done \(loaded (\d+/\d+)', open(f[-1], errors='ignore').read()); return m and m.group(1)
def perm(a, b):
    x = a + b; obs = st.mean(a) - st.mean(b); n = len(a)
    c = [st.mean([x[i] for i in s]) - st.mean([x[i] for i in range(len(x)) if i not in s]) for s in itertools.combinations(range(len(x)), n)]
    return dict(diff=obs, p_one=sum(v >= obs - 1e-9 for v in c) / len(c), n_perm=len(c))
OUT = dict(runs={}, arms={}, tests={})
for arm in ('kdpv_rel', 'kd0_rel', 'kd8_rel', 'kdorig_rel'):
    for s in (1, 2, 3):
        tag = '%s_s%d' % (arm, s); v = official('%s/second_%s/%s/eval/epoch_80/val/default' % (V, arm, tag))
        if v: OUT['runs'][tag] = dict(car=v[0], ped=v[1], cyc=v[2], mAP=sum(v) / 3, loadcheck=loadcheck(arm, tag))
def ref(repo, tag):
    v = official('%s/%s/output/kitti_models/second/%s/eval/epoch_80/val/default' % (R, repo, tag)); return sum(v) / 3
OUT['arms']['released_ft'] = [ref('adljepa-sigreg', 'released_s%d' % s) for s in (1, 2, 3)]
OUT['arms']['adljepa_theirenv_s1_8'] = [ref('adljepa-pristine', 'theirenv_ft_s%d' % s) for s in range(1, 9)]
for arm in ('kdpv_rel', 'kd0_rel', 'kd8_rel', 'kdorig_rel'):
    v = [OUT['runs'][k]['mAP'] for k in sorted(OUT['runs']) if k.startswith(arm + '_')]
    if v: OUT['arms'][arm] = v
summ = {k: dict(n=len(v), mean=st.mean(v), sd=st.stdev(v) if len(v) > 1 else None) for k, v in OUT['arms'].items()}
OUT['summary'] = summ
for arm in ('kdpv_rel', 'kd8_rel', 'kdorig_rel'):
    if len(OUT['arms'].get(arm, [])) == 3:
        OUT['tests'][arm] = {c: perm(OUT['arms'][arm], OUT['arms'][c]) for c in ('released_ft', 'kd0_rel', 'adljepa_theirenv_s1_8') if len(OUT['arms'].get(c, [])) >= 3}
json.dump(OUT, open(R + '/deep/q44_interim.json', 'w'), indent=1)
for k, s in summ.items(): print('%-24s n=%d %.2f +- %s' % (k, s['n'], s['mean'], '%.2f' % s['sd'] if s['sd'] else '-'))
for a, t in OUT['tests'].items():
    for c, r in t.items(): print('%s vs %s: %+.2f p %.3f' % (a, c, r['diff'], r['p_one']))
