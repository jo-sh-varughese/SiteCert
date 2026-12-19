"""Week 2: is the HED stain perturbation weak, or is the encoder stain-invariant?

At IMP: pixel and optical-density change under HED-light/strong, then unpaired C2ST/MMD and the
paired displacement ratio (stain shift of a slide / distance between slides) for ImageNet
ResNet-50 and Lunit BT ResNet-50.  ->  results/week2/stain_invariance_check.json
"""
import json, sys, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from sitecert.workspace import activate; activate()
from sitecert.data.stress import StressSpec, apply
from sitecert.data.stream import Encoder
from sitecert.data.synthetic import _stable_hash
from reports.real_drift_audit import colour_descriptor, perm_c2st, site_key
from sitecert.drift.covariate import mmd_test
recs = [json.loads(l) for l in open('data/tiles/index.jsonl') if l.strip()]
mine = sorted([r for r in recs if site_key(r) == 'PRT'], key=lambda r: r['slide_id'])
order = np.random.default_rng(0).permutation(len(mine))
A = [mine[i] for i in order[:len(mine)//2]]; B = [mine[i] for i in order[len(mine)//2:]]
load = lambda r: np.load(f"data/tiles/{r['source']}/{r['slide_id']}.npy")
out = {'site': 'PRT', 'n_half_a': len(A), 'n_half_b': len(B)}
for s in ['light', 'strong']:
    d = [np.abs(apply(load(r), StressSpec(s), _stable_hash(r['slide_id'])).astype(int) - load(r)).mean() for r in B]
    od = [colour_descriptor(apply(load(r), StressSpec(s), _stable_hash(r['slide_id'])))[:2] - colour_descriptor(load(r))[:2] for r in B]
    out[s] = {'mean_abs_pixel_change': float(np.mean(d)), 'mean_abs_HE_od_change': np.abs(od).mean(0).tolist()}
    print(s, out[s], flush=True)
for name in ['resnet50', 'lunit_bt_rn50']:
    enc = Encoder(name)
    a = np.stack([enc(load(r)).astype(np.float32).mean(0) for r in A])
    for s in ['none', 'strong']:
        b = np.stack([enc(apply(load(r), StressSpec(s), _stable_hash(r['slide_id']))).astype(np.float32).mean(0) for r in B])
        c = perm_c2st(a, b, n_perm=500); m = mmd_test(a, b, n_perm=500)
        out[f'{name}:{s}'] = {'c2st_auc': c['auc'], 'c2st_p': c['p'], 'mmd_p': m.p_value}
        print(name, s, out[f'{name}:{s}'], flush=True)
    # paired view: how far does stain move a slide's embedding relative to between-slide spread?
    clean = np.stack([enc(load(r)).astype(np.float32).mean(0) for r in B])
    pert = np.stack([enc(apply(load(r), StressSpec('strong'), _stable_hash(r['slide_id']))).astype(np.float32).mean(0) for r in B])
    within = np.linalg.norm(pert - clean, axis=1).mean()
    between = np.mean([np.linalg.norm(clean[i] - clean[j]) for i in range(len(clean)) for j in range(i+1, len(clean))])
    out[f'{name}:shift_ratio'] = float(within / between)
    print(name, 'HED-strong displacement / between-slide distance =', round(within / between, 3), flush=True)
json.dump(out, open("results/week2/stain_invariance_check.json", "w"), indent=2)
