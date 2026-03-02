#!/usr/bin/env python3
"""
Definitive Forecasting Experiment (v6) — 1-step-ahead + robust Z-scoring
=========================================================================
Fixes the v5 Z-scoring bug (min_std=1e-8 → explosive Z-scores for
low-variance repos, test MAE=271).

Key improvements:
  - min_std = 0.5 prevents extreme Z-scores from near-constant repos
  - Clip Z-scored targets to [-10, 10] as safety net
  - Non-deep baselines (Naive, SMA-3) computed on same Z-scored data
  - Per-repo average MAE reported alongside global MAE
  - Comprehensive statistical comparison of ALL models

Models: SAMTv1, LSTM, StdTransformer, Naive Persistence, SMA-3
Output: forecast_results_v6.json
"""

import os, json, pickle, math, time as timer
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error

# =================================================================
# CONFIG
# =================================================================
D_MODEL = 256
N_HEAD = 4
N_LAYERS_T = 4
N_LAYERS_L = 2
W_SIZE = 14
STRIDE = 4
CODE_DIM = 6
TIME_DIM = 2
TEXT_DIM = 768

EPOCHS = 150
LR = 1e-4
WD = 1e-5
WARMUP = 10
PATIENCE = 25
CLIP = 1.0
DROP = 0.1
BS = 1
ACCUM = 8
SEED = 42
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "forecast_results_v6.json"

# Z-SCORE CONFIG
MIN_STD = 0.5   # Minimum per-repo std to prevent extreme Z-scores
Z_CLIP = 10.0   # Clip Z-scores to [-Z_CLIP, Z_CLIP]
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10

# =================================================================
# MODELS
# =================================================================

class TWA(nn.Module):
    """Temporal Window Attention — local window + sparse global anchors."""
    def __init__(self, d, nh, w, s, dr=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nh, dropout=dr, batch_first=True)
        self.w = w; self.s = s
    def forward(self, x, nw=False):
        B, T, D = x.shape
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
        for i in range(T):
            lo = max(0, i - self.w)
            mask[i, lo:i+1] = False
            for k in range(0, i, self.s):
                mask[i, k] = False
        o, w = self.attn(x, x, x, attn_mask=mask, need_weights=nw)
        return o, w

class TransformerBlockTWA(nn.Module):
    def __init__(self, d, nh, w, s, dr=0.1):
        super().__init__()
        self.twa = TWA(d, nh, w, s, dr)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d*4), nn.GELU(), nn.Dropout(dr), nn.Linear(d*4, d), nn.Dropout(dr))
    def forward(self, x, nw=False):
        r = x; x = self.n1(x); a, w = self.twa(x, nw); x = r + a
        r = x; x = self.n2(x); x = r + self.ff(x)
        return x, w

class PosEnc(nn.Module):
    def __init__(self, d, mx=512):
        super().__init__()
        pe = torch.zeros(mx, d)
        pos = torch.arange(mx).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0)/d))
        pe[:, 0::2] = torch.sin(pos*div)
        pe[:, 1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class SAMTv1(nn.Module):
    """Original softmax-gated SAMT with TWA."""
    def __init__(self):
        super().__init__()
        self.tp = nn.Linear(TEXT_DIM, D_MODEL)
        self.cp = nn.Linear(CODE_DIM, D_MODEL)
        self.mp = nn.Linear(TIME_DIM, D_MODEL)
        self.gate = nn.Linear(D_MODEL*3, 3)
        self.pe = PosEnc(D_MODEL)
        self.layers = nn.ModuleList([TransformerBlockTWA(D_MODEL, N_HEAD, W_SIZE, STRIDE, DROP) for _ in range(N_LAYERS_T)])
        self.pred = nn.Linear(D_MODEL, 1)
        self.drop = nn.Dropout(DROP)
    def forward(self, te, co, ti, nw=False):
        zt = self.tp(te); zc = self.cp(co); zm = self.mp(ti)
        g = torch.softmax(self.gate(torch.cat([zt,zc,zm], dim=-1)), dim=-1)
        z = g[...,0:1]*zt + g[...,1:2]*zc + g[...,2:3]*zm
        z = self.drop(self.pe(z))
        ws = []
        for layer in self.layers:
            z, w = layer(z, nw)
            if nw: ws.append(w)
        o = self.pred(z)
        if nw: return o, g, ws
        return o

class LSTM(nn.Module):
    """LSTM baseline — code + time features only."""
    def __init__(self):
        super().__init__()
        self.cp = nn.Linear(CODE_DIM, D_MODEL)
        self.mp = nn.Linear(TIME_DIM, D_MODEL)
        self.lstm = nn.LSTM(D_MODEL, D_MODEL, N_LAYERS_L, batch_first=True, dropout=DROP)
        self.pred = nn.Linear(D_MODEL, 1)
        self.drop = nn.Dropout(DROP)
    def forward(self, co, ti):
        z = self.drop(self.cp(co) + self.mp(ti))
        o, _ = self.lstm(z)
        return self.pred(o)

class StdTrans(nn.Module):
    """Standard Transformer baseline — code + time, global attention."""
    def __init__(self):
        super().__init__()
        self.cp = nn.Linear(CODE_DIM, D_MODEL)
        self.mp = nn.Linear(TIME_DIM, D_MODEL)
        self.pe = PosEnc(D_MODEL)
        el = nn.TransformerEncoderLayer(D_MODEL, N_HEAD, D_MODEL*4, DROP, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(el, N_LAYERS_T)
        self.pred = nn.Linear(D_MODEL, 1)
        self.drop = nn.Dropout(DROP)
    def forward(self, co, ti):
        z = self.drop(self.pe(self.cp(co) + self.mp(ti)))
        T = z.size(1)
        cm = torch.triu(torch.ones(T, T, device=z.device), diagonal=1).bool()
        o = self.tr(z, mask=cm)
        return self.pred(o)

# =================================================================
# DATASET
# =================================================================

class DS(Dataset):
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = pickle.load(f)
        self.data = [d for d in self.data if len(d["target"]) >= 5]
        # Per-repo Z-score using training-only statistics (first 70%)
        # with robust minimum std to prevent extreme Z-scores
        n_capped = 0
        n_clipped_vals = 0
        n_total = 0
        stds_raw = []
        for d in self.data:
            t = np.array(d["target"]).flatten()
            tr_end = max(1, int(len(t) * TRAIN_RATIO))
            mu = float(t[:tr_end].mean())
            sigma_raw = float(t[:tr_end].std())
            stds_raw.append(sigma_raw)
            sigma = max(sigma_raw, MIN_STD)
            if sigma_raw < MIN_STD:
                n_capped += 1
            z = (t - mu) / sigma
            n_clipped_vals += int(np.sum(np.abs(z) > Z_CLIP))
            n_total += len(z)
            z = np.clip(z, -Z_CLIP, Z_CLIP)
            d["target"] = z.tolist()
            d["_mu"] = mu
            d["_sigma"] = sigma
            # Store raw targets for non-deep baseline computation
            d["_z_targets"] = z.tolist()
        
        pct = 100.0 * n_clipped_vals / max(1, n_total)
        print(f"  Loaded {len(self.data)} repos (>= 5 windows), Z-scored per-repo")
        print(f"  Z-score: min_std={MIN_STD}, clip=[-{Z_CLIP},{Z_CLIP}]")
        print(f"  Repos with std < {MIN_STD} (capped): {n_capped}/{len(self.data)} ({100*n_capped/len(self.data):.1f}%)")
        print(f"  Values clipped: {n_clipped_vals}/{n_total} ({pct:.2f}%)")
        stds_raw = np.array(stds_raw)
        print(f"  Per-repo std: min={stds_raw.min():.4f} median={np.median(stds_raw):.4f} mean={stds_raw.mean():.4f} max={stds_raw.max():.4f}")

    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        d = self.data[i]
        return {
            "code_feat": torch.tensor(d["code_feat"], dtype=torch.float32),
            "text_embeds": torch.tensor(d["text_embeds"], dtype=torch.float32),
            "time_feat": torch.tensor(d["time_feat"], dtype=torch.float32),
            "target": torch.tensor(d["target"], dtype=torch.float32),
        }

def coll(batch):
    """Collate with 1-step-ahead target shift and temporal split masks."""
    c = pad_sequence([b["code_feat"] for b in batch], batch_first=True)
    t = pad_sequence([b["text_embeds"] for b in batch], batch_first=True)
    m = pad_sequence([b["time_feat"] for b in batch], batch_first=True)
    y_orig = pad_sequence([b["target"] for b in batch], batch_first=True)
    
    B, T_max = c.shape[0], c.shape[1]
    ls = [len(b["target"]) for b in batch]
    
    mk = torch.zeros(B, T_max, dtype=torch.bool)
    for i, l in enumerate(ls):
        mk[i, :l] = True
    
    # Shift target by 1: target_shifted[t] = target_original[t+1]
    y_shifted = torch.zeros_like(y_orig)
    forecast_mask = torch.zeros(B, T_max, dtype=torch.bool)
    for i, l in enumerate(ls):
        l = int(l)
        if l < 2:
            continue
        y_shifted[i, :l-1] = y_orig[i, 1:l]
        forecast_mask[i, :l-1] = True
    
    # Temporal split masks (on forecast-valid positions only)
    tr_m = torch.zeros(B, T_max, dtype=torch.bool)
    va_m = torch.zeros(B, T_max, dtype=torch.bool)
    te_m = torch.zeros(B, T_max, dtype=torch.bool)
    for i, l in enumerate(ls):
        l = int(l)
        eff = l - 1
        if eff < 3:
            tr_m[i, :eff] = True
            continue
        tr_end = max(1, int(eff * TRAIN_RATIO))
        va_end = max(tr_end + 1, int(eff * (TRAIN_RATIO + VAL_RATIO)))
        tr_m[i, :tr_end] = True
        va_m[i, tr_end:va_end] = True
        te_m[i, va_end:eff] = True
    
    return {
        "code_feat": c, "text_embeds": t, "time_feat": m,
        "target": y_shifted,
        "mask": forecast_mask,
        "train_mask": tr_m, "val_mask": va_m, "test_mask": te_m
    }

# =================================================================
# NON-DEEP BASELINES (per-repo, on Z-scored targets)
# =================================================================

def compute_non_deep_baselines(dataset):
    """Compute Naive Persistence and SMA-3 baselines per-repo, then aggregate."""
    naive_errors = []
    sma3_errors = []
    naive_per_repo = []
    sma3_per_repo = []
    
    for d in dataset.data:
        z = np.array(d["_z_targets"])
        T = len(z)
        eff = T - 1  # effective positions after shift
        if eff < 3:
            continue
        
        tr_end = max(1, int(eff * TRAIN_RATIO))
        va_end = max(tr_end + 1, int(eff * (TRAIN_RATIO + VAL_RATIO)))
        
        # Test positions: va_end to eff-1
        # For position t in test, predict z[t+1] from z[0..t]
        repo_naive_errs = []
        repo_sma3_errs = []
        
        for t in range(va_end, eff):
            true_val = z[t + 1]  # next-step target
            
            # Naive Persistence: pred = z[t]
            naive_err = abs(z[t] - true_val)
            naive_errors.append(naive_err)
            repo_naive_errs.append(naive_err)
            
            # SMA-3: pred = mean of last 3 available values
            start = max(0, t - 2)
            sma_pred = np.mean(z[start:t+1])
            sma_err = abs(sma_pred - true_val)
            sma3_errors.append(sma_err)
            repo_sma3_errs.append(sma_err)
        
        if repo_naive_errs:
            naive_per_repo.append(np.mean(repo_naive_errs))
            sma3_per_repo.append(np.mean(repo_sma3_errs))
    
    results = {
        "naive": {
            "global_mae": float(np.mean(naive_errors)),
            "per_repo_mean_mae": float(np.mean(naive_per_repo)),
            "per_repo_median_mae": float(np.median(naive_per_repo)),
            "n_windows": len(naive_errors),
            "n_repos": len(naive_per_repo),
        },
        "sma3": {
            "global_mae": float(np.mean(sma3_errors)),
            "per_repo_mean_mae": float(np.mean(sma3_per_repo)),
            "per_repo_median_mae": float(np.median(sma3_per_repo)),
            "n_windows": len(sma3_errors),
            "n_repos": len(sma3_per_repo),
        },
        "naive_errors": naive_errors,
        "sma3_errors": sma3_errors,
    }
    return results

# =================================================================
# FORWARD FNS
# =================================================================
def fwd3(m, b, d):
    return m(b["text_embeds"].to(d), b["code_feat"].to(d), b["time_feat"].to(d))
def fwd2(m, b, d):
    return m(b["code_feat"].to(d), b["time_feat"].to(d))

# =================================================================
# TRAINING
# =================================================================

def get_lr(ep, wu, tot, blr, mlr=1e-6):
    if ep < wu: return blr*(ep+1)/wu
    pr = (ep-wu)/max(tot-wu,1)
    return mlr + 0.5*(blr-mlr)*(1+math.cos(math.pi*pr))

def train(model, trl, val, dev, name, ff, epochs=EPOCHS, lr=LR, accum=ACCUM):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    crit = nn.L1Loss(reduction="none")
    best, bs, wait, hist, t0 = 1e9, None, 0, [], timer.time()
    print(f"\n  Training {name} ({sum(p.numel() for p in model.parameters()):,} params) ...")

    for ep in range(epochs):
        clr = get_lr(ep, WARMUP, epochs, lr)
        for pg in opt.param_groups: pg["lr"] = clr
        model.train()
        tl, tw = 0., 0
        opt.zero_grad()
        step = 0
        for batch in trl:
            pred = ff(model, batch, dev)
            tgt = batch["target"].to(dev)
            msk = (batch["mask"] & batch["train_mask"]).to(dev).unsqueeze(-1)
            if pred.shape != tgt.shape: tgt = tgt.view_as(pred)
            if msk.sum() < 1: continue
            loss = (crit(pred, tgt)*msk).sum()/(msk.sum()+1e-8)
            if torch.isnan(loss) or torch.isinf(loss): continue
            (loss/accum).backward()
            tl += loss.item()*msk.sum().item()
            tw += msk.sum().item()
            step += 1
            if step % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step(); opt.zero_grad()
        if step % accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step(); opt.zero_grad()

        tm = tl/max(tw,1)
        vm = evl(model, val, dev, ff, mask_key="val_mask")
        hist.append({"ep":ep+1,"t":round(tm,5),"v":round(vm,5)})
        if vm < best:
            best = vm; bs = {k:v.clone() for k,v in model.state_dict().items()}; wait=0
        else: wait+=1
        if (ep+1)%10==0 or ep==0 or wait==0:
            print(f"    Ep {ep+1:3d}: t={tm:.4f} v={vm:.4f} best={best:.4f} lr={clr:.1e} [{timer.time()-t0:.0f}s]")
        if wait>=PATIENCE:
            print(f"    Early stop ep {ep+1}"); break

    if bs: model.load_state_dict(bs)
    print(f"  {name}: best_val={best:.4f} in {timer.time()-t0:.0f}s ({ep+1} ep)")
    return best, hist

def evl(m, ld, d, ff, mask_key="val_mask"):
    m.eval()
    cr = nn.L1Loss(reduction="none")
    tl, tc = 0., 0
    with torch.no_grad():
        for b in ld:
            p = ff(m, b, d); t = b["target"].to(d)
            mk = (b["mask"] & b[mask_key]).to(d).unsqueeze(-1)
            if p.shape != t.shape: t = t.view_as(p)
            if mk.sum() < 1: continue
            l = (cr(p,t)*mk).sum().item()
            if not (np.isnan(l) or np.isinf(l)): tl+=l; tc+=mk.sum().item()
    return tl/max(tc,1)

def cpred(m, ld, d, ff, mask_key="test_mask"):
    """Collect predictions on specified mask."""
    m.eval()
    ps, ts = [], []
    with torch.no_grad():
        for b in ld:
            p = ff(m, b, d); t = b["target"].to(d)
            mk = (b["mask"] & b[mask_key]).to(d)
            if p.dim()==3 and p.size(-1)==1: p=p.squeeze(-1)
            if t.dim()==3 and t.size(-1)==1: t=t.squeeze(-1)
            if p.shape!=t.shape: t=t.view_as(p)
            valid = mk.bool()
            pv = p[valid].cpu().numpy()
            tv = t[valid].cpu().numpy()
            ok = np.isfinite(pv) & np.isfinite(tv)
            ps.extend(pv[ok].tolist())
            ts.extend(tv[ok].tolist())
    return np.array(ps), np.array(ts)

def cpred_per_repo(m, ld, d, ff, mask_key="test_mask"):
    """Collect per-repo predictions for per-repo MAE computation."""
    m.eval()
    per_repo = []  # list of (pred_array, true_array) per repo
    with torch.no_grad():
        for b in ld:
            p = ff(m, b, d); t = b["target"].to(d)
            mk = (b["mask"] & b[mask_key]).to(d)
            if p.dim()==3 and p.size(-1)==1: p=p.squeeze(-1)
            if t.dim()==3 and t.size(-1)==1: t=t.squeeze(-1)
            if p.shape!=t.shape: t=t.view_as(p)
            
            B = p.shape[0]
            for bi in range(B):
                valid = mk[bi].bool()
                if valid.sum() < 1:
                    continue
                pv = p[bi][valid].cpu().numpy()
                tv = t[bi][valid].cpu().numpy()
                ok = np.isfinite(pv) & np.isfinite(tv)
                if ok.sum() > 0:
                    per_repo.append((pv[ok], tv[ok]))
    return per_repo

# =================================================================
# STATS
# =================================================================

def cd(ea, eb):
    n=len(ea); gt=sum(1 for a,b in zip(ea,eb) if a>b); lt=sum(1 for a,b in zip(ea,eb) if a<b)
    return (gt-lt)/n

def interp(d):
    a=abs(d)
    if a<.147: return "negligible"
    if a<.33: return "small"
    if a<.474: return "medium"
    return "large"

def pw_tests(errs):
    ns=list(errs.keys()); res=[]
    for i in range(len(ns)):
        for j in range(i+1,len(ns)):
            a,b=ns[i],ns[j]; ea,eb=errs[a],errs[b]
            n=min(len(ea),len(eb)); ea,eb=ea[:n],eb[:n]
            try: st,p=wilcoxon(ea,eb)
            except: st,p=0.,1.
            d=cd(ea,eb); e=interp(d)
            res.append({"a":a,"b":b,"W":float(st),"p":float(p),"d":float(d),"e":e,
                        "ma":float(np.mean(ea)),"mb":float(np.mean(eb)),"n":n})
            print(f"    {a} vs {b}: δ={d:+.3f}({e}) MAE_a={np.mean(ea):.4f} MAE_b={np.mean(eb):.4f}")
    return res

# =================================================================
# ATTENTION ANALYSIS
# =================================================================

def attn_samt(m, ld, d, mx=200):
    m.eval()
    ls = {i:{"e":[],"l":[]} for i in range(len(m.layers))}
    with torch.no_grad():
        bc=0
        for b in ld:
            if bc>=mx: break
            te,co,ti = b["text_embeds"].to(d), b["code_feat"].to(d), b["time_feat"].to(d)
            mk = b["mask"].to(d)
            if te.shape[1]==0: continue
            _, _, ws = m(te, co, ti, nw=True)
            for li, w in enumerate(ws):
                aw=w.cpu().numpy()
                for bi in range(aw.shape[0]):
                    vl=int(mk[bi].sum().item())
                    if vl<2: continue
                    av=aw[bi,:vl,:vl]; eps=1e-10
                    ent=float(-np.sum(av*np.log(av+eps),axis=-1).mean())
                    qi=np.arange(vl).reshape(-1,1); ki=np.arange(vl).reshape(1,-1)
                    lm=(qi-ki>=0)&(qi-ki<=W_SIZE)
                    lr=float(np.sum(av*lm)/max(np.sum(av),eps))
                    ls[li]["e"].append(ent); ls[li]["l"].append(lr)
            bc+=1
    su=[]
    for li in sorted(ls.keys()):
        if not ls[li]["e"]: continue
        ea,la=np.array(ls[li]["e"]),np.array(ls[li]["l"])
        su.append({"layer":li,"e_m":float(ea.mean()),"e_s":float(ea.std()),
                    "l_m":float(la.mean()),"l_s":float(la.std()),"n":len(ea)})
        print(f"    L{li}: H={ea.mean():.3f}±{ea.std():.3f} local={la.mean():.3f}±{la.std():.3f}")
    return su

def attn_std(m, ld, d, mx=200):
    m.eval()
    ls={}
    with torch.no_grad():
        bc=0
        for b in ld:
            if bc>=mx: break
            co,ti=b["code_feat"].to(d),b["time_feat"].to(d); mk=b["mask"].to(d)
            x=m.cp(co)+m.mp(ti)
            for li, layer in enumerate(m.tr.layers):
                xn=layer.norm1(x)
                ao,aw=layer.self_attn(xn,xn,xn,need_weights=True)
                x=x+ao
                xn2=layer.norm2(x)
                ff_out=layer.linear2(layer.dropout(layer.activation(layer.linear1(xn2))))
                x=x+ff_out
                if li not in ls: ls[li]={"e":[],"t3":[]}
                aw_np=aw.cpu().numpy()
                for bi in range(aw_np.shape[0]):
                    vl=int(mk[bi].sum().item())
                    if vl<2: continue
                    av=aw_np[bi,:vl,:vl]; eps=1e-10
                    ent=float(-np.sum(av*np.log(av+eps),axis=-1).mean())
                    sa=np.sort(av,axis=-1)[:,::-1]
                    t3=float(sa[:,:min(3,vl)].sum(axis=1).mean())
                    ls[li]["e"].append(ent); ls[li]["t3"].append(t3)
            bc+=1
    su=[]
    for li in sorted(ls.keys()):
        ea,ta=np.array(ls[li]["e"]),np.array(ls[li]["t3"])
        su.append({"layer":li,"e_m":float(ea.mean()),"e_s":float(ea.std()),
                    "t3_m":float(ta.mean()),"n":len(ea)})
        print(f"    StdT L{li}: H={ea.mean():.3f}±{ea.std():.3f} top3={ta.mean():.3f}")
    return su

def gates_analysis(m, ld, d):
    m.eval()
    ag=[]
    with torch.no_grad():
        for b in ld:
            te,co,ti=b["text_embeds"].to(d),b["code_feat"].to(d),b["time_feat"].to(d)
            mk=b["mask"].to(d)
            if te.shape[1]==0: continue
            _,g,_=m(te,co,ti,nw=True)
            for bi in range(g.shape[0]):
                vl=int(mk[bi].sum().item())
                if vl<1: continue
                ag.append(g[bi,:vl,:].cpu().numpy().mean(axis=0))
    ag=np.array(ag)
    r={"text":float(ag[:,0].mean()),"text_s":float(ag[:,0].std()),
       "code":float(ag[:,1].mean()),"code_s":float(ag[:,1].std()),
       "time":float(ag[:,2].mean()),"time_s":float(ag[:,2].std()),"n":len(ag)}
    print(f"    text={r['text']:.3f}±{r['text_s']:.3f} "
          f"code={r['code']:.3f}±{r['code_s']:.3f} "
          f"time={r['time']:.3f}±{r['time_s']:.3f}")
    return r

# =================================================================
# MAIN
# =================================================================

def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("="*60)
    print("FORECAST v6 — 1-step-ahead + robust per-repo Z-score")
    print("="*60)
    print(f"Device: {DEV}")
    if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name()}")

    df="cached_data_verified.pkl"
    if not os.path.exists(df): df="cached_data_cleaned.pkl"
    ds=DS(df)
    print(f"  {len(ds)} repos, within-repo temporal split 70/10/20")
    print(f"  TARGET SHIFT = 1 (predict next-step effort)")
    print(f"  Z-SCORE: per-repo, min_std={MIN_STD}, clip=[-{Z_CLIP},{Z_CLIP}]")

    # ===============================================================
    # NON-DEEP BASELINES (before GPU training)
    # ===============================================================
    print("\n" + "="*60)
    print("NON-DEEP BASELINES (on Z-scored targets, 1-step-ahead)")
    print("="*60)
    
    nd_results = compute_non_deep_baselines(ds)
    
    print(f"\n  Naive Persistence:")
    print(f"    Global MAE:          {nd_results['naive']['global_mae']:.4f}")
    print(f"    Per-repo mean MAE:   {nd_results['naive']['per_repo_mean_mae']:.4f}")
    print(f"    Per-repo median MAE: {nd_results['naive']['per_repo_median_mae']:.4f}")
    print(f"    N windows: {nd_results['naive']['n_windows']}, N repos: {nd_results['naive']['n_repos']}")
    
    print(f"\n  SMA-3:")
    print(f"    Global MAE:          {nd_results['sma3']['global_mae']:.4f}")
    print(f"    Per-repo mean MAE:   {nd_results['sma3']['per_repo_mean_mae']:.4f}")
    print(f"    Per-repo median MAE: {nd_results['sma3']['per_repo_median_mae']:.4f}")
    print(f"    N windows: {nd_results['sma3']['n_windows']}, N repos: {nd_results['sma3']['n_repos']}")

    R = {}
    R["non_deep"] = {
        "naive": {k: v for k, v in nd_results["naive"].items()},
        "sma3": {k: v for k, v in nd_results["sma3"].items()},
    }

    # ===============================================================
    # DEEP MODELS
    # ===============================================================
    loader=DataLoader(ds,batch_size=BS,shuffle=True,collate_fn=coll)
    eval_loader=DataLoader(ds,batch_size=BS,shuffle=False,collate_fn=coll)

    # --- SAMTv1 ---
    print("\n"+"="*60)
    print("1/3  SAMTv1 (text+code+time, TWA, softmax gates)")
    print("="*60)
    torch.manual_seed(SEED)
    s1=SAMTv1().to(DEV)
    s1_mae,s1_h=train(s1,loader,eval_loader,DEV,"SAMTv1",fwd3)

    # --- LSTM ---
    print("\n"+"="*60)
    print("2/3  LSTM (code+time)")
    print("="*60)
    torch.manual_seed(SEED)
    lstm=LSTM().to(DEV)
    lstm_mae,lstm_h=train(lstm,loader,eval_loader,DEV,"LSTM",fwd2)

    # --- StdTransformer ---
    print("\n"+"="*60)
    print("3/3  StdTransformer (code+time, global attn)")
    print("="*60)
    torch.manual_seed(SEED)
    std=StdTrans().to(DEV)
    std_mae,std_h=train(std,loader,eval_loader,DEV,"StdTrans",fwd2)

    # ===============================================================
    # PREDICTIONS ON TEST SET
    # ===============================================================
    print("\n"+"="*60)
    print("PREDICTIONS (test_mask = last 20%)")
    print("="*60)
    
    # Global MAE
    ps1,ts1 = cpred(s1,eval_loader,DEV,fwd3,"test_mask")
    plm,tlm = cpred(lstm,eval_loader,DEV,fwd2,"test_mask")
    pst,tst = cpred(std,eval_loader,DEV,fwd2,"test_mask")

    def safe_mae(t,p):
        mask=np.isfinite(t)&np.isfinite(p)
        if mask.sum()==0: return float('nan')
        return float(mean_absolute_error(t[mask],p[mask]))

    ms1=safe_mae(ts1,ps1)
    mlm=safe_mae(tlm,plm)
    mst=safe_mae(tst,pst)

    print(f"\n  Global MAE (test):")
    print(f"    SAMTv1:      {ms1:.4f}")
    print(f"    LSTM:        {mlm:.4f}")
    print(f"    StdTrans:    {mst:.4f}")
    print(f"    Naive:       {nd_results['naive']['global_mae']:.4f}")
    print(f"    SMA-3:       {nd_results['sma3']['global_mae']:.4f}")

    R["mae_test"]={"SAMTv1":ms1,"LSTM":mlm,"StdTransformer":mst,
                   "Naive":nd_results['naive']['global_mae'],
                   "SMA3":nd_results['sma3']['global_mae']}

    # Per-repo MAE for deep models
    pr_s1 = cpred_per_repo(s1, eval_loader, DEV, fwd3, "test_mask")
    pr_lm = cpred_per_repo(lstm, eval_loader, DEV, fwd2, "test_mask")
    pr_st = cpred_per_repo(std, eval_loader, DEV, fwd2, "test_mask")
    
    def per_repo_stats(pr_list):
        maes = [float(np.mean(np.abs(p - t))) for p, t in pr_list]
        return {
            "per_repo_mean_mae": float(np.mean(maes)),
            "per_repo_median_mae": float(np.median(maes)),
            "n_repos": len(maes),
        }
    
    prs1 = per_repo_stats(pr_s1)
    prlm = per_repo_stats(pr_lm)
    prst = per_repo_stats(pr_st)
    
    print(f"\n  Per-repo mean MAE (test):")
    print(f"    SAMTv1:      {prs1['per_repo_mean_mae']:.4f}")
    print(f"    LSTM:        {prlm['per_repo_mean_mae']:.4f}")
    print(f"    StdTrans:    {prst['per_repo_mean_mae']:.4f}")
    print(f"    Naive:       {nd_results['naive']['per_repo_mean_mae']:.4f}")
    print(f"    SMA-3:       {nd_results['sma3']['per_repo_mean_mae']:.4f}")
    
    print(f"\n  Per-repo median MAE (test):")
    print(f"    SAMTv1:      {prs1['per_repo_median_mae']:.4f}")
    print(f"    LSTM:        {prlm['per_repo_median_mae']:.4f}")
    print(f"    StdTrans:    {prst['per_repo_median_mae']:.4f}")
    print(f"    Naive:       {nd_results['naive']['per_repo_median_mae']:.4f}")
    print(f"    SMA-3:       {nd_results['sma3']['per_repo_median_mae']:.4f}")

    R["per_repo"] = {
        "SAMTv1": prs1, "LSTM": prlm, "StdTransformer": prst,
    }

    # Full evaluation (all positions)
    print("\n  --- FULL EVAL (all positions) ---")
    fps1,fts1 = cpred(s1,eval_loader,DEV,fwd3,"mask")
    fplm,ftlm = cpred(lstm,eval_loader,DEV,fwd2,"mask")
    fpst,ftst = cpred(std,eval_loader,DEV,fwd2,"mask")

    fms1=safe_mae(fts1,fps1)
    fmlm=safe_mae(ftlm,fplm)
    fmst=safe_mae(ftst,fpst)

    print(f"  SAMTv1 (full):    {fms1:.4f}")
    print(f"  LSTM   (full):    {fmlm:.4f}")
    print(f"  StdTrans(full):   {fmst:.4f}")
    R["mae_full"]={"SAMTv1":fms1,"LSTM":fmlm,"StdTransformer":fmst}

    # ===============================================================
    # STATISTICAL TESTS — ALL MODELS
    # ===============================================================
    print("\n"+"="*60)
    print("STATISTICAL TESTS — DEEP MODELS (test windows)")
    print("="*60)
    deep_errs={"SAMTv1":np.abs(ts1-ps1),"LSTM":np.abs(tlm-plm),"StdTransformer":np.abs(tst-pst)}
    deep_tests=pw_tests(deep_errs)
    R["tests_deep"]=deep_tests

    print("\n"+"="*60)
    print("STATISTICAL TESTS — DEEP vs NON-DEEP (test windows)")
    print("="*60)
    # Align lengths for comparison
    n_test = min(len(np.abs(ts1-ps1)), len(nd_results['naive_errors']), len(nd_results['sma3_errors']))
    all_errs = {
        "SAMTv1": np.abs(ts1-ps1)[:n_test],
        "LSTM": np.abs(tlm-plm)[:n_test],
        "Naive": np.array(nd_results['naive_errors'])[:n_test],
        "SMA3": np.array(nd_results['sma3_errors'])[:n_test],
    }
    all_tests = pw_tests(all_errs)
    R["tests_all"] = all_tests

    # ===============================================================
    # ATTENTION ANALYSIS
    # ===============================================================
    print("\n"+"="*60)
    print("ATTENTION ANALYSIS")
    print("="*60)
    print("  SAMTv1:")
    sa1=attn_samt(s1,eval_loader,DEV)
    R["samt_attn"]=sa1

    print("\n  StdTransformer:")
    sta=attn_std(std,eval_loader,DEV)
    R["std_attn"]=sta

    # ===============================================================
    # GATE WEIGHTS
    # ===============================================================
    print("\n"+"="*60)
    print("GATE WEIGHTS (SAMTv1)")
    print("="*60)
    g1=gates_analysis(s1,eval_loader,DEV)
    R["gates"]=g1

    # ===============================================================
    # TRAINING HISTORIES + CONFIG
    # ===============================================================
    R["history"]={"SAMTv1":s1_h,"LSTM":lstm_h,"StdTrans":std_h}
    R["config"]={
        "d_model":D_MODEL,"nhead":N_HEAD,"window":W_SIZE,"stride":STRIDE,
        "epochs":EPOCHS,"lr":LR,"accum":ACCUM,"drop":DROP,
        "patience":PATIENCE,"total_repos":len(ds),
        "split":"within-repo temporal 70/10/20",
        "target_shift":1,
        "task":"1-step-ahead next-window forecasting",
        "z_score":"per-repo, min_std=0.5, clip=[-10,10]"
    }

    with open(OUT,"w") as f: json.dump(R,f,indent=2)
    print(f"\nSaved to {OUT}")

    # ===============================================================
    # FINAL SUMMARY
    # ===============================================================
    print(f"\n{'='*60}")
    print("FINAL SUMMARY — 1-step-ahead forecasting (Z-scored, robust)")
    print(f"{'='*60}")
    print(f"  Global MAE  (test):  SAMTv1={ms1:.4f}  LSTM={mlm:.4f}  StdT={mst:.4f}  Naive={nd_results['naive']['global_mae']:.4f}  SMA3={nd_results['sma3']['global_mae']:.4f}")
    print(f"  PerRepo MAE (test):  SAMTv1={prs1['per_repo_mean_mae']:.4f}  LSTM={prlm['per_repo_mean_mae']:.4f}  StdT={prst['per_repo_mean_mae']:.4f}  Naive={nd_results['naive']['per_repo_mean_mae']:.4f}  SMA3={nd_results['sma3']['per_repo_mean_mae']:.4f}")
    print(f"  Full   MAE  (all):   SAMTv1={fms1:.4f}  LSTM={fmlm:.4f}  StdT={fmst:.4f}")
    
    # Ranked by global test MAE
    ranked = sorted(R["mae_test"].items(), key=lambda x: x[1])
    print(f"\n  Ranking (global test MAE):")
    for rank, (name, mae) in enumerate(ranked, 1):
        print(f"    {rank}. {name}: {mae:.4f}")
    
    print(f"{'='*60}")

if __name__=="__main__":
    main()
