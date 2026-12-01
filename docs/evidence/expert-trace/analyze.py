#!/usr/bin/env python3
"""Offline analysis of expert-routing traces (GGML_TRACE_EXPERTS binary files).
record: u16 layer, u16 n_used, u32 n_tokens, n_tokens*n_used u16 expert ids.
usage: analyze.py DIR --classes code,german,toolcall,longctx --nprompt code=70,... [--out results.json]
Own implementation (numpy + stdlib). Phases: prefill = first P tokens (P from the 'prompt eval time ... / P tokens' log line), decode = rest."""
import sys, os, json, argparse, struct, re, math
from collections import OrderedDict
import numpy as np

def load(path):
    b = open(path, 'rb').read(); pos = 0; per = {}; rec_sizes = {}
    while pos < len(b):
        il, nu, nt = struct.unpack_from('<HHI', b, pos); pos += 8
        a = np.frombuffer(b, dtype='<u2', count=nu * nt, offset=pos).reshape(nt, nu); pos += 2 * nu * nt
        per.setdefault(il, []).append(a)
    layers = sorted(per)
    arr = {il: np.concatenate(per[il], 0) for il in layers}
    rec = {il: [x.shape[0] for x in per[il]] for il in layers}
    return layers, arr, rec

def entropy_bits(c):
    p = c / c.sum(); p = p[p > 0]; return float(-(p * np.log2(p)).sum())

def skew(acc, E):  # acc: [T,k] one layer
    c = np.bincount(acc.ravel().astype(np.int64), minlength=E).astype(np.float64)
    s = np.sort(c)[::-1]; tot = s.sum()
    return dict(entropy=entropy_bits(c), max_entropy=math.log2(E), top10=float(s[:max(1, round(.10*E))].sum()/tot), top25=float(s[:round(.25*E)].sum()/tot),
                top50=float(s[:round(.5*E)].sum()/tot), unused=int((c == 0).sum()))

def static_hit(cnt_prof, acc, N):  # per-layer top-N by profile counts, evaluated on acc [T,k]
    top = np.argsort(-cnt_prof, kind='stable')[:N]; m = np.zeros(len(cnt_prof), bool); m[top] = True
    return m[acc].mean()

class LRU:
    def __init__(s, cap): s.cap = cap; s.d = OrderedDict()
    def access(s, k):
        d = s.d
        if k in d: d.move_to_end(k); return True
        d[k] = 1
        if len(d) > s.cap: d.popitem(last=False)
        return False

class SLRU:  # probation + protected; new -> probation MRU; hit in probation -> protected MRU (overflow demotes protected LRU to probation MRU)
    def __init__(s, cap, prot_frac=0.8):
        s.cap = cap; s.pcap = max(1, int(round(cap * prot_frac))) if cap > 1 else 0; s.prob = OrderedDict(); s.prot = OrderedDict()
    def access(s, k):
        if k in s.prot: s.prot.move_to_end(k); return True
        if k in s.prob:
            del s.prob[k]; s.prot[k] = 1
            if len(s.prot) > s.pcap:
                o, _ = s.prot.popitem(last=False); s.prob[o] = 1
            while len(s.prob) + len(s.prot) > s.cap: s.prob.popitem(last=False)
            return True
        s.prob[k] = 1
        while len(s.prob) + len(s.prot) > s.cap: s.prob.popitem(last=False)
        return False

def sim_dynamic(kind, acc_by_layer, layers, E, frac, scope):
    """acc_by_layer[il]: [T,k] decode accesses. scope 'layer': each layer own cache of frac*E; 'global': one pool of frac*E*L over keys (il,e), layers cycled per token.
    returns (hit_all, hit_second_half). order within a token as recorded."""
    T = acc_by_layer[layers[0]].shape[0]; L = len(layers); mk = LRU if kind == 'lru' else SLRU
    if scope == 'layer': caches = {il: mk(max(1, round(frac * E))) for il in layers}
    else: g = mk(max(1, round(frac * E * L)))
    h = np.zeros(2); n = np.zeros(2)
    lists = {il: acc_by_layer[il].tolist() for il in layers}
    for t in range(T):
        half = 1 if t >= T // 2 else 0
        for il in layers:
            c = caches[il] if scope == 'layer' else g
            for e in lists[il][t]:
                ok = c.access(e if scope == 'layer' else (il, e)); h[half] += ok; n[half] += 1
    return float((h.sum()) / n.sum()), float(h[1] / n[1])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--classes', default='code,german,toolcall,longctx')
    ap.add_argument('--nprompt', required=True); ap.add_argument('--out', default='results.json'); ap.add_argument('--E', type=int, default=256)
    a = ap.parse_args(); E = a.E; classes = a.classes.split(','); NP = {kv.split('=')[0]: int(kv.split('=')[1]) for kv in a.nprompt.split(',')}
    FR = [.10, .20, .30, .40, .50, .70, .90]; R = {'classes': classes, 'E': E, 'fracs': FR, 'nprompt': NP}
    D = {}; P = {}
    for c in classes:
        layers, arr, rec = load(os.path.join(a.dir, c + '.bin')); T = arr[layers[0]].shape[0]
        p = NP[c]; assert p < T, (c, p, T)
        # the last layer only evaluates the output rows during prefill (inp_out_ids pruning), so it has fewer prefill rows;
        # decode rows are the last (T-p) rows of every layer
        assert all(arr[l].shape[0] >= T - p for l in layers)
        D[c] = {l: arr[l][-(T - p):] for l in layers}; P[c] = {l: arr[l][:arr[l].shape[0] - (T - p)] for l in layers}
        R.setdefault('meta', {})[c] = dict(layers=layers, n_tokens=T, n_prefill=p, n_decode=T - p, n_records_layer0=len(rec[layers[0]]), record_sizes_layer0=rec[layers[0]], n_used=int(arr[layers[0]].shape[1]))
        print(c, 'layers', len(layers), 'T', T, 'prefill', p, 'decode', T - p, flush=True)
    layers = R['meta'][classes[0]]['layers']; L = len(layers)
    # --- skew
    R['skew'] = {}
    for c in classes:
        sd = [skew(D[c][l], E) for l in layers]; sp = [skew(P[c][l], E) for l in layers]
        R['skew'][c] = {'decode': {k: float(np.mean([s[k] for s in sd])) for k in sd[0]}, 'decode_layers_top25_min_max': [min(s['top25'] for s in sd), max(s['top25'] for s in sd)],
                        'prefill': {k: float(np.mean([s[k] for s in sp])) for k in sp[0]},
                        'decode_top25_per_layer': [s['top25'] for s in sd], 'decode_entropy_per_layer': [s['entropy'] for s in sd]}
        # coverage of prefill batches: fraction of experts touched per record per layer; and decode token-to-token overlap
        cov = []; 
        arrs = load(os.path.join(a.dir, c + '.bin'))
        recs = arrs[2]
        for l in layers:
            full = arrs[1][l]; offs = np.cumsum([0] + recs[l]); npl = full.shape[0] - (R['meta'][c]['n_tokens'] - NP[c])
            for i in range(len(recs[l])):
                if offs[i + 1] <= npl and recs[l][i] > 1: cov.append((recs[l][i], len(np.unique(full[offs[i]:offs[i + 1]])) / E))
        R['skew'][c]['prefill_batch_coverage'] = {str(n): float(np.mean([x for m, x in cov if m == n])) for n in sorted(set(m for m, _ in cov))}
        ov = [np.mean([len(set(D[c][l][t]) & set(D[c][l][t - 1])) / D[c][l].shape[1] for t in range(1, D[c][l].shape[0])]) for l in layers]
        R['skew'][c]['decode_overlap_prev_token'] = float(np.mean(ov))
        # decode unique experts per window of 16 tokens
        w = []
        for l in layers:
            x = D[c][l]
            for s in range(0, x.shape[0] - 15, 16): w.append(len(np.unique(x[s:s + 16])) / E)
        R['skew'][c]['decode_unique_per_16tok'] = float(np.mean(w))
    # --- static: counts
    cnt = {ph: {c: {l: np.bincount((D if ph == 'decode' else P)[c][l].ravel().astype(np.int64), minlength=E).astype(np.float64) for l in layers} for c in classes} for ph in ('decode', 'prefill')}
    R['static'] = {}
    for ph in ('decode', 'prefill'):
        src = D if ph == 'decode' else P
        for tgt in classes:
            for prof in classes:
                for f in FR:
                    N = round(f * E)
                    if prof == tgt:  # honest self: profile from first half of the trace, evaluated on second half; plus in-sample oracle
                        half = {l: src[tgt][l].shape[0] // 2 for l in layers}
                        pc = {l: np.bincount(src[tgt][l][:half[l]].ravel().astype(np.int64), minlength=E).astype(np.float64) for l in layers}
                        hs = np.mean([static_hit(pc[l], src[tgt][l][half[l]:], N) if src[tgt][l].shape[0] - half[l] > 0 else np.nan for l in layers])
                        ho = np.mean([static_hit(cnt[ph][tgt][l], src[tgt][l], N) for l in layers])
                        R['static'].setdefault(ph, {}).setdefault(tgt, {}).setdefault('self_halfsplit', {})[f] = float(hs)
                        R['static'][ph][tgt].setdefault('self_oracle', {})[f] = float(ho)
                    else:
                        h = np.mean([static_hit(cnt[ph][prof][l], src[tgt][l], N) for l in layers])
                        R['static'].setdefault(ph, {}).setdefault(tgt, {}).setdefault('from_' + prof, {})[f] = float(h)
                    # random baseline = f
    # global static pool: top frac*E*L (l,e) pairs by profile, across layers
    R['static_global'] = {}
    for tgt in classes:
        for prof in classes:
            allc = np.concatenate([cnt['decode'][prof][l] for l in layers])
            for f in FR:
                Ntot = round(f * E * L); sel = np.zeros(len(allc), bool); sel[np.argsort(-allc, kind='stable')[:Ntot]] = True
                m = {l: sel[i * E:(i + 1) * E] for i, l in enumerate(layers)}
                if prof == tgt: continue
                R['static_global'].setdefault(tgt, {}).setdefault('from_' + prof, {})[f] = float(np.mean([m[l][D[tgt][l]].mean() for l in layers]))
    # --- pooled transfer: profile = sum of decode counts of all OTHER classes (a "generic" profile), evaluated on the target's decode
    R['static_pooled_others'] = {}
    for tgt in classes:
        pc = {l: sum(cnt['decode'][o][l] for o in classes if o != tgt) for l in layers}
        R['static_pooled_others'][tgt] = {f: float(np.mean([static_hit(pc[l], D[tgt][l], round(f * E)) for l in layers])) for f in FR}
    # --- prefill: expert coverage of a contiguous window of w tokens (per layer, mean over windows), from classes with a long prefill
    R['prefill_window_coverage'] = {}
    for c in classes:
        if R['meta'][c]['n_prefill'] < 1000: continue
        res = {}
        for w in (16, 32, 64, 128, 256, 512, 1024, 2048):
            vals = []
            for l in layers[:-1]:
                x = P[c][l]
                for s0 in range(0, x.shape[0] - w + 1, w): vals.append(len(np.unique(x[s0:s0 + w])) / E)
            if vals: res[w] = float(np.mean(vals))
        R['prefill_window_coverage'][c] = res
    # --- prefill fetch model: for 512-token batches, experts to fetch per layer = unique experts in batch NOT in the static cache (profile = decode counts of same class / pooled others)
    R['prefill_fetch'] = {}
    for c in classes:
        if R['meta'][c]['n_prefill'] < 1000: continue
        out = {}
        pco = {l: sum(cnt['decode'][o][l] for o in classes if o != c) for l in layers}
        for f in FR:
            N = round(f * E); fetched = []; uniq = []
            for l in layers[:-1]:
                top = np.argsort(-pco[l], kind='stable')[:N]; m = np.zeros(E, bool); m[top] = True
                x = P[c][l]
                for s0 in range(0, x.shape[0] - 511, 512):
                    u = np.unique(x[s0:s0 + 512]); uniq.append(len(u)); fetched.append(int((~m[u]).sum()))
            out[f] = dict(unique_per_batch=float(np.mean(uniq)), fetched_per_batch=float(np.mean(fetched)))
        R['prefill_fetch'][c] = out
    # --- dynamic (decode)
    R['dynamic'] = {}
    for c in classes:
        for kind in ('lru', 'slru'):
            for scope in ('layer', 'global'):
                for f in FR:
                    h, h2 = sim_dynamic(kind, D[c], layers, E, f, scope)
                    R['dynamic'].setdefault(c, {}).setdefault(f'{kind}_{scope}', {})[f] = [h, h2]
        print('dyn done', c, flush=True)
    # --- prefill dynamic: accesses per prefill batch (unique experts per batch per layer are loaded once); LRU in token order is not meaningful -> report batch coverage only
    json.dump(R, open(a.out, 'w'), indent=1)

if __name__ == '__main__': main()
