"""Predict headline click rates with frozen Qwen embeddings or a LoRA regression head.

The regression target is 100 times the observed CTR. LoRA adds a within-test
demeaned loss to the squared error. Both modes export test_id,idx,pred in
probability units. See README.md for the historical checkpoint selection rule.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")
SCALE = 100.0  # target = CTR * 100 (percent)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_data():
    df = pd.read_csv(os.path.join(DATA, "headline_tests.csv"), keep_default_na=False)
    df["idx"] = df.groupby("test_id", sort=False).cumcount()
    df["ctr"] = np.where(df.impressions > 0, df.clicks / df.impressions.clip(lower=1), 0.0)
    sp = pd.read_csv(os.path.join(DATA, "splits.csv"))
    df = df.merge(sp, on="test_id", how="left", validate="many_to_one")
    if df.split.isna().any():
        raise ValueError("splits.csv is missing test identifiers")
    df["tcode"] = pd.factorize(df.test_id)[0]
    return df


def cache_id(model, texts):
    digest = hashlib.sha256(model.encode())
    for text in texts:
        digest.update(b"\0" + text.encode())
    return digest.hexdigest()[:16]


def top1(df, pred, split):
    """Share of tests in `split` where argmax(pred) is the argmax(true CTR) (first index on ties, like simulate.js)."""
    d = df.assign(pred=pred)[df.split == split]
    hit = n = 0
    for _, g in d.groupby("tcode", sort=False):
        c, p = g.ctr.values, g.pred.values
        hit += int(np.argmax(c) == np.argmax(p))
        n += 1
    return hit / n


def metrics(df, pred_pct):
    out = {}
    for s in ["train", "val", "test"]:
        m = (df.split == s).values
        out[s + "_top1"] = top1(df, pred_pct, s)
        out[s + "_mse"] = float(np.mean((pred_pct[m] - SCALE * df.ctr.values[m]) ** 2))
    return out


def write_pred(df, pred_pct, tag):
    p = np.clip(pred_pct / SCALE, 1e-4, None)
    path = os.path.join(DATA, f"pred_{tag}.csv")
    pd.DataFrame({"test_id": df.test_id, "idx": df.idx, "pred": np.round(p, 7)}).to_csv(
        path, index=False
    )
    print("wrote", path, flush=True)


def tok_batches(tok, texts, bs):
    for i in range(0, len(texts), bs):
        yield i, tok(texts[i : i + bs], padding=True, return_tensors="pt")


def pool(h, mask, how):
    if how == "mean":
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1)
    # last non-pad token (right padding)
    last = mask.sum(1) - 1
    return h[torch.arange(h.size(0), device=h.device), last]


def load_model(name):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16).cuda()
    return tok, model


# ---------------------------------------------------------------- embedding + ridge
def run_emb(a):
    t0 = time.time()
    df = load_data()
    texts = df.headline.tolist()
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"emb_{cache_id(a.model, texts)}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        E = {"mean": z["mean"], "last": z["last"]}
    else:
        tok, model = load_model(a.model)
        model.eval()
        E = {"mean": [], "last": []}
        with torch.no_grad():
            for i, b in tok_batches(tok, [t + tok.eos_token for t in texts], a.emb_bs):
                b = {k: v.cuda() for k, v in b.items()}
                h = model(**b).last_hidden_state.float()
                E["mean"].append(pool(h, b["attention_mask"], "mean").cpu().numpy())
                E["last"].append(pool(h, b["attention_mask"], "last").cpu().numpy())
        E = {k: np.concatenate(v).astype(np.float32) for k, v in E.items()}
        np.savez(cache, **E)
    print(f"embeddings ready ({time.time() - t0:.0f}s)", flush=True)

    y = SCALE * df.ctr.values
    tr = (df.split == "train").values
    best = None
    for how in ["mean", "last"]:
        X = E[how].astype(np.float64)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        X = (X - mu) / sd
        Xt, yt = X[tr], y[tr]
        ym = yt.mean()
        G = Xt.T @ Xt
        b = Xt.T @ (yt - ym)
        for alpha in [1, 10, 100, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]:
            w = np.linalg.solve(G + alpha * np.eye(G.shape[0]), b)
            p = X @ w + ym
            vt = top1(df, p, "val")
            vm = float(np.mean((p[df.split == "val"] - y[(df.split == "val").values]) ** 2))
            print(
                f"  pool={how:4s} alpha={alpha:>9g}  val top1={100 * vt:.2f}%  val mse={vm:.4f}",
                flush=True,
            )
            if best is None or (vt, -vm) > (best[0], -best[1]):
                best = (vt, vm, how, alpha, p)
    vt, vm, how, alpha, p = best
    m = metrics(df, p)
    m.update(pool=how, alpha=alpha, model=a.model, wall_s=round(time.time() - t0))
    print("BEST", json.dumps(m), flush=True)
    json.dump(m, open(os.path.join(DATA, f"pred_{a.tag}_metrics.json"), "w"), indent=1)
    write_pred(df, p, a.tag)


# ---------------------------------------------------------------- LoRA regression
# The bottom `freeze_layers`
# decoder layers are frozen and get no LoRA, so their outputs are computed once and cached (bf16, CPU RAM);
# training runs only the top layers (with LoRA), the final norm, mean-pooling and a linear head.
# Headlines are right-padded and attention is plain causal, so padding never affects real tokens.
def run_layers(core, layers, h):
    from transformers.masking_utils import create_causal_mask

    B, L, _ = h.shape
    pos = torch.arange(L, device=h.device).unsqueeze(0).expand(B, L)
    mask = create_causal_mask(
        config=core.config,
        inputs_embeds=h,
        attention_mask=None,
        past_key_values=None,
        position_ids=pos,
    )
    pe = core.rotary_emb(h, pos)
    for layer in layers:
        h = layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos)
        if isinstance(h, tuple):
            h = h[0]
    return h


def top_forward(core, layers, h, lens):
    h = core.norm(run_layers(core, layers, h))
    L = h.shape[1]
    m = (torch.arange(L, device=h.device)[None, :] < lens[:, None]).float().unsqueeze(-1)
    return (h.float() * m).sum(1) / m.sum(1)


def pad_cache(cache, idx):
    lens = torch.tensor([cache[i].shape[0] for i in idx])
    L = int(lens.max())
    out = torch.zeros(len(idx), L, cache[idx[0]].shape[1], dtype=cache[idx[0]].dtype)
    for k, i in enumerate(idx):
        out[k, : lens[k]] = cache[i]
    return out.cuda(non_blocking=True), lens.cuda()


def build_cache(core, tok, texts, K, path):
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    order = np.argsort([len(x) for x in ids])
    cache = [None] * len(texts)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(order), 512):
            idx = order[s : s + 512]
            lens = [len(ids[i]) for i in idx]
            x = torch.full((len(idx), max(lens)), tok.pad_token_id, dtype=torch.long)
            for k, i in enumerate(idx):
                x[k, : lens[k]] = torch.tensor(ids[i])
            h = (
                run_layers(core, core.layers[:K], core.embed_tokens(x.cuda()))
                .to(torch.bfloat16)
                .cpu()
            )
            for k, i in enumerate(idx):
                cache[i] = h[k, : lens[k]].clone()
    torch.save(cache, path)
    return cache


def run_lora(a):
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    seed_all(a.seed)
    df = load_data()
    y = SCALE * df.ctr.values
    tok, core = load_model(a.model)
    texts = [t + tok.eos_token for t in df.headline.tolist()]
    nl = core.config.num_hidden_layers
    K = a.freeze_layers
    os.makedirs(CACHE, exist_ok=True)
    cache = build_cache(
        core, tok, texts, K, os.path.join(CACHE, f"{cache_id(a.model, texts)}_L{K}.pt")
    )
    print(f"cache of layer-{K} states ready ({time.time() - t0:.0f}s)", flush=True)
    cfg = LoraConfig(
        r=a.rank,
        lora_alpha=2 * a.rank,
        lora_dropout=0.0,
        layers_to_transform=list(range(K, nl)),
        layers_pattern="layers",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    pm = get_peft_model(core, cfg)
    pm.print_trainable_parameters()
    layers = core.layers[K:]
    tr = (df.split == "train").values
    head = nn.Linear(core.config.hidden_size, 1).cuda()
    nn.init.zeros_(head.weight)
    nn.init.constant_(head.bias, float(y[tr].mean()))
    lora_p = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_p, "lr": a.lr}, {"params": head.parameters(), "lr": a.head_lr}],
        weight_decay=0.0,
    )

    def fwd(idx):
        h, lens = pad_cache(cache, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = top_forward(core, layers, h, lens)
        return head(z).squeeze(-1)

    def predict(rows):
        pm.eval()
        out = np.empty(len(rows))
        order = np.argsort([cache[i].shape[0] for i in rows])
        with torch.no_grad():
            for s in range(0, len(rows), 512):
                o = order[s : s + 512]
                out[o] = fwd(rows[o]).float().cpu().numpy()
        pm.train()
        return out

    # batches of whole tests so the within-test term is defined
    tc = df.tcode.values
    tri = np.flatnonzero(tr)
    tri = tri[np.argsort(tc[tri], kind="stable")]
    groups = np.split(tri, np.flatnonzero(np.diff(tc[tri])) + 1)
    spe = math.ceil(len(groups) / a.tests_per_batch)
    total = spe * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / (0.05 * total))
        * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))),
    )
    eval_every = max(1, spe // a.evals_per_epoch)
    # The historical run selected a checkpoint before duplicate filtering.
    # Keep this choice separate from the filtered evaluation and calibration.
    selection = df.copy() if a.include_val_duplicates else df
    if a.include_val_duplicates:
        selection.loc[selection.split == "val_dup", "split"] = "val"
    vrows = np.flatnonzero((selection.split == "val").values)
    yt = torch.tensor(y, dtype=torch.float32)
    best, hist, step = None, [], 0
    rng = np.random.default_rng(a.seed)
    pm.train()
    for ep in range(a.epochs):
        perm = rng.permutation(len(groups))
        for s in range(spe):
            gs = [groups[j] for j in perm[s * a.tests_per_batch : (s + 1) * a.tests_per_batch]]
            idx = np.concatenate(gs)
            gid = torch.tensor(
                np.concatenate([np.full(len(g), k) for k, g in enumerate(gs)])
            ).cuda()
            pred = fwd(idx)
            tgt = yt[idx].cuda()
            mse = ((pred - tgt) ** 2).mean()
            loss = mse
            if a.lam > 0:
                ng = len(gs)
                cnt = torch.zeros(ng, device="cuda").index_add_(0, gid, torch.ones_like(tgt))
                pmn = torch.zeros(ng, device="cuda").index_add_(0, gid, pred) / cnt
                tmn = torch.zeros(ng, device="cuda").index_add_(0, gid, tgt) / cnt
                loss = loss + a.lam * (((pred - pmn[gid]) - (tgt - tmn[gid])) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_p + list(head.parameters()), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(
                    f"  ep {ep} step {step}/{total} loss {loss.item():.4f} mse {mse.item():.4f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
            if step % eval_every == 0 or step == total:
                pv = np.full(len(df), -1e9)
                pv[vrows] = predict(vrows)
                vt = top1(selection, pv, "val")
                vmse = float(np.mean((pv[vrows] - y[vrows]) ** 2))
                hist.append(dict(step=step, epoch=round(step / spe, 2), val_top1=vt, val_mse=vmse))
                print(
                    f"EVAL step {step} ep {step / spe:.2f}  val top1={100 * vt:.2f}%  val mse={vmse:.4f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
                if best is None or (vt, -vmse) > (best[0], -best[1]):
                    sd = {
                        k: v.detach().cpu().clone()
                        for k, v in pm.state_dict().items()
                        if "lora" in k
                    }
                    best = (
                        vt,
                        vmse,
                        step,
                        sd,
                        {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    )
    vt, vmse, bstep, sd, hsd = best
    pm.load_state_dict(sd, strict=False)
    head.load_state_dict(hsd)
    p = predict(np.arange(len(df)))
    m = metrics(df, p)
    m.update(
        best_step=bstep,
        best_epoch=round(bstep / spe, 2),
        rank=a.rank,
        lr=a.lr,
        head_lr=a.head_lr,
        epochs=a.epochs,
        lam=a.lam,
        tests_per_batch=a.tests_per_batch,
        freeze_layers=K,
        model=a.model,
        seed=a.seed,
        selection_includes_duplicates=a.include_val_duplicates,
        wall_s=round(time.time() - t0),
        history=hist,
    )
    print("BEST", json.dumps({k: v for k, v in m.items() if k != "history"}), flush=True)
    json.dump(m, open(os.path.join(DATA, f"pred_{a.tag}_metrics.json"), "w"), indent=1)
    write_pred(df, p, a.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["emb", "lora"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument(
        "--emb_bs",
        type=int,
        default=256,
        help="headlines per forward pass in emb mode (lower it if the GPU runs out of memory)",
    )
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--freeze_layers", type=int, default=14)
    ap.add_argument("--tests_per_batch", type=int, default=16)
    ap.add_argument("--evals_per_epoch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument(
        "--include-val-duplicates",
        action="store_true",
        help="Use the original, unfiltered validation set for LoRA checkpoint selection only.",
    )
    a = ap.parse_args()
    if not a.tag or any(not (c.isalnum() or c in "_-") for c in a.tag):
        ap.error("--tag must use letters, digits, underscores or hyphens")
    if a.include_val_duplicates and a.mode != "lora":
        ap.error("--include-val-duplicates is only available for LoRA")
    seed_all(a.seed)
    (run_emb if a.mode == "emb" else run_lora)(a)
