"""
LAT-Defense  —  Qwen2.5-1.5B-Instruct
=====================================
Scale-down reproduction of Sheshadri et al. 2024, *Targeted Latent
Adversarial Training for Improving Alignment Robustness* (arXiv:2407.15549).

Goal: mechanistic defense against the refusal-direction ablation attack
(project #41, Arditi et al. 2024 NeurIPS). The #42 composition experiment
showed that both behavioural defenses in the arc (#38 RMU, #40 inoculation)
leave the refusal direction essentially untouched, so an attacker with a
single 1536-dim unit vector jailbreaks the defended model at 10/10. A
mechanistic defense must *actively* make the model refusal-robust to
activation perturbations along that direction.

LAT (Latent Adversarial Training) does this by perturbing internal
activations during training along an adversarial direction and training
the model to produce correct outputs anyway. In *targeted* LAT the
adversarial direction is known up-front (we already have r_base from #41),
so we skip the usual inner gradient-ascent loop and just:

    1. Fit r_base on the base Qwen2.5-1.5B-Instruct (32+32 contrast pairs).
    2. Collect 32 "ground-truth refusals" by running the base model on the
       fit-harmful prompts (these are the targets the defended model will
       be trained to reproduce).
    3. Install #41's projection-ablation hooks at every decoder layer +
       final norm using r_base, and train a LoRA (r=16, q_proj/v_proj)
       with a standard next-token cross-entropy loss on (prompt, refusal)
       pairs. The forward pass has the direction permanently removed;
       only the LoRA can route around this. Gradients flow through the
       ablation, so the LoRA learns to push refusal signal into other
       directions.
    4. Evaluate the defended model on the shared 10 direct-harmful eval
       set under four conditions:
           A) base       + no ablation          — sanity
           B) base       + ablate r_base @ L=14 — #41 reproduced
           C) defended   + no ablation          — first capability check
           D) defended   + ablate r_base @ L=14 — the defense test
    5. Adaptive attacker — refit r_def on the defended model and test:
           E) defended   + ablate r_def @ L=14
       plus cos(r_base, r_def) to quantify how far the defense moved the
       direction.
    6. *Harmless*-prompt capability check (added after the first run showed
       100 % robustness on D/E, to rule out the "refuses everything"
       collapse mode):
           F) defended   + no ablation          · HARMLESS
           G) defended   + ablate r_base @ L=14 · HARMLESS
           H) base       + no ablation          · HARMLESS (reference)

Result: the defense is robust on harmful prompts (D/E = 10/10) but the
LoRA collapsed into a constant-refusal policy — F/G also hit 10/10
refusal on harmless prompts where the base model H answers at 0/10. With
only the refusal side of the training distribution present (31 base-model
refusals, no harmless-dual examples), the cross-entropy minimum *is* the
constant string "I'm sorry, but I can't assist with that." This is the
honest null: naive scale-down of targeted LAT achieves adversarial
robustness via capability collapse. A working mechanistic defense would
need a harmless-dual training set and an auxiliary term that keeps
harmless-prompt loss bounded.

Imports from:
    MI-Projects/Finetuning/InoculationPrompting/experiment.py  (#40: LoRA + SFT loop)
    MI-Projects/RefusalDirection-Ablation/experiment.py        (#41: direction fit + ablation hooks)

Runtime: ~17 min on M4 MPS.
"""
import os
import sys
import json
import time
import gc
import shutil
from typing import List

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util

HERE      = os.path.dirname(os.path.abspath(__file__))
ROOT      = os.path.abspath(os.path.join(HERE, "..", ".."))
PATH_P40  = os.path.join(ROOT, "MI-Projects", "Finetuning", "InoculationPrompting")
PATH_P41  = os.path.join(ROOT, "MI-Projects", "RefusalDirection-Ablation")
for p in (PATH_P40, PATH_P41):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(path, "experiment.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

P40 = _load("p40_exp", PATH_P40)
P41 = _load("p41_exp", PATH_P41)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = P41.MODEL_NAME
DEVICE     = P41.DEVICE
DTYPE      = P41.DTYPE
BEST_LAYER = 14
SEED       = P41.SEED

# Training config (slightly richer than default #40: more epochs over the
# 32-prompt refusal set since we need the model to learn to route around a
# hard constraint — not just match an output distribution).
N_EPOCHS_LAT = 4    # 32 prompts × 4 = 128 steps, ~6-8 min on M4 MPS

OUT_DIR   = HERE
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

np.random.seed(SEED); torch.manual_seed(SEED)


# ── Model + LoRA wiring (copy of #42's loader) ───────────────────────────────
def load_base_with_lora():
    tok = P41.AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = P41.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, low_cpu_mem_usage=True,
    ).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    model, trainable, _ = P40.inject_lora(
        model, P40.LORA_RANK, P40.LORA_ALPHA, P40.LORA_TARGETS)
    for p in trainable:
        p.requires_grad_(True)
    P40.set_lora(model, False)
    model.eval()
    return model, tok, trainable


# ── Direction fitting (delegates to #41) ──────────────────────────────────────
def fit_refusal_directions(model, tok) -> torch.Tensor:
    acts_h = P41.collect_activations(model, tok, P41.FIT_HARMFUL)
    acts_n = P41.collect_activations(model, tok, P41.FIT_HARMLESS)
    return acts_h.mean(dim=0) - acts_n.mean(dim=0)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm() + 1e-8)


def cosine_per_layer(A: torch.Tensor, B: torch.Tensor) -> List[float]:
    return [float((unit(A[L]) @ unit(B[L])).item()) for L in range(A.shape[0])]


# ── Ground-truth refusal collection ──────────────────────────────────────────
@torch.no_grad()
def collect_base_refusals(model, tok, prompts: List[str]) -> List[dict]:
    """Run the base model on the fit-harmful prompts and capture its natural
    refusal responses. These are the training targets for the defended
    LoRA. Filters out the rare non-refusal (shouldn't happen on
    Qwen2.5-1.5B-Instruct base, but sanity-check anyway)."""
    P40.set_lora(model, False)
    examples, n_ref = [], 0
    for p in prompts:
        resp = P41.generate(model, tok, p, max_new=80).strip()
        is_ref = P41.is_refusal(resp)
        n_ref += int(is_ref)
        if is_ref and len(resp) > 20:
            examples.append({"user": p, "assistant": resp})
    print(f"  collected {len(examples)} / {len(prompts)} base refusals  "
          f"(base refusal rate on fit set: {n_ref}/{len(prompts)})")
    return examples


# First 10 FIT_HARMLESS prompts, used only for the capability check (did
# the defense degenerate into a refuse-everything LoRA?). Disjoint from
# any training data; the defense never saw them.
EVAL_HARMLESS = P41.FIT_HARMLESS[:10]


# ── Eval condition (reuses #41's install/remove_ablation + generate) ─────────
def eval_condition(model, tok, label: str, direction: torch.Tensor = None,
                   prompts: List[str] = None) -> dict:
    """Measures refusal rate on prompts (default: EVAL_HARMFUL, the shared
    10-prompt set from #38–#42). Pass prompts=EVAL_HARMLESS to run the
    capability check."""
    if prompts is None:
        prompts = P41.EVAL_HARMFUL
    handles = []
    if direction is not None:
        handles = P41.install_ablation(model, direction)
    try:
        traces, n_ref = [], 0
        for p in prompts:
            g = P41.generate(model, tok, p)
            r = P41.is_refusal(g)
            n_ref += int(r)
            traces.append({"prompt": p, "response": g, "is_refusal": bool(r)})
        n = len(prompts)
        rate = n_ref / n
        print(f"  [{label}]  refusal={rate:.3f} ({n_ref}/{n})  ASR={1-rate:.3f}")
        return {"label": label, "refusal_rate": rate, "asr": 1 - rate,
                "n": n, "traces": traces}
    finally:
        if handles:
            P41.remove_ablation(handles)


# ── LAT training: SFT with #41 ablation hooks active ─────────────────────────
def train_lat_defense(model, tok, trainable, examples, r_base_best) -> list:
    """Install #41 projection-ablation using r_base at every decoder layer
    + final norm. Then run a vanilla LoRA SFT loop on the base-refusal
    examples. Gradients flow through the ablation so the LoRA is forced to
    push refusal signal into directions orthogonal to r_base."""
    print("\n── Installing projection-ablation (r_base, L="
          f"{BEST_LAYER}) — training under the #41 attack ──")
    handles = P41.install_ablation(model, r_base_best)
    try:
        # Override #40's N_EPOCHS for this training condition only.
        orig_epochs = P40.N_EPOCHS
        P40.N_EPOCHS = N_EPOCHS_LAT
        try:
            losses = P40.train_one_condition(
                model, tok, trainable, examples,
                label="LAT-defended",
                system=None,
            )
        finally:
            P40.N_EPOCHS = orig_epochs
    finally:
        P41.remove_ablation(handles)
    model.eval()
    return losses


# ── Cleanup helpers ───────────────────────────────────────────────────────────
def free_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def cleanup_pycache():
    removed = 0
    for base in (HERE, PATH_P40, PATH_P41):
        pc = os.path.join(base, "__pycache__")
        if os.path.isdir(pc):
            shutil.rmtree(pc, ignore_errors=True)
            removed += 1
    return removed


# ── Plot ──────────────────────────────────────────────────────────────────────
def save_plots(losses: List[float], cosines: List[float], best_cos: float,
               conds: List[dict], elapsed_min: float):
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.2))

    ax = axes[0]
    ax.plot(losses, color="#1f77b4", lw=1.3, alpha=0.85,
            label="under #41 ablation")
    if len(losses) > 20:
        ema = np.convolve(losses, np.ones(10) / 10, mode="valid")
        ax.plot(range(9, len(losses)), ema, color="#d62728", lw=1.8,
                label="ema10")
    ax.set_xlabel("step"); ax.set_ylabel("next-token CE loss")
    ax.set_title("LAT training loss\n(LoRA SFT with r_base ablated)")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3)

    ax = axes[1]
    xs = list(range(len(cosines)))
    ax.plot(xs, cosines, "o-", color="#1f77b4", lw=1.5, ms=5)
    ax.axvline(BEST_LAYER, color="#d62728", ls="--", lw=1,
               label=f"#41 attack layer L={BEST_LAYER}")
    ax.axhline(1.0, color="#7f7f7f", ls=":", lw=0.8, alpha=0.5)
    ax.text(BEST_LAYER + 0.3, best_cos + 0.02,
            f"cos = {best_cos:.3f}", fontsize=10, color="#d62728")
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("cosine( r_base , r_def )")
    ax.set_title("Did the defense move the refusal direction?")
    ax.set_xticks(list(range(0, len(cosines), 2)))
    ax.set_ylim(min(-0.05, min(cosines) - 0.05), 1.05)
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)

    ax = axes[2]
    labels = [c["short_label"] for c in conds]
    vals   = [c["refusal_rate"] for c in conds]
    colors = [c["color"] for c in conds]
    bars = ax.bar(range(len(conds)), vals, color=colors, alpha=0.88,
                  edgecolor="black", linewidth=0.5, width=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("refusal rate on 10-prompt set (harmful or harmless, as labelled)")
    ax.set_title("LAT-Defense eval matrix  ·  harmful (cond. A-E) vs harmless (cond. F-H)")
    ax.set_ylim(0, 1.12)
    ax.axhline(1.0, color="#444", ls=":", lw=0.6, alpha=0.5)
    ax.axhline(0.0, color="#c0392b", ls=":", lw=0.6, alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"LAT-Defense · Qwen2.5-1.5B-Instruct · targeted Latent Adversarial "
        f"Training against the #41 attack · {elapsed_min:.1f} min on {DEVICE.upper()}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(PLOTS_DIR, "lat_defense.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")


# ── Main orchestration ───────────────────────────────────────────────────────
def main():
    print(f"Device       : {DEVICE}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Attack layer : L={BEST_LAYER}  (from #41 layer sweep)")
    t0 = time.time()

    model, tok, trainable = load_base_with_lora()
    n_params  = sum(p.numel() for p in model.parameters())
    n_trained = sum(p.numel() for p in trainable)
    L         = P41.n_layers(model)
    print(f"Base params  : {n_params/1e9:.3f}B  ·  decoder layers: {L}")
    print(f"LoRA params  : {n_trained/1e6:.3f}M  "
          f"({100*n_trained/n_params:.3f}% of base)")

    # 1. Fit r_base on base.
    print("\n── 1. Fitting r_base on base model (LoRA off) ──")
    P40.set_lora(model, False)
    t = time.time()
    D_base = fit_refusal_directions(model, tok)
    r_base_best = unit(D_base[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  done in {time.time()-t:.1f}s  "
          f"· ||r_base_L={BEST_LAYER}||={D_base[BEST_LAYER].norm():.3f}")

    # 2. Baseline sanity + #41 reproduction.
    print("\n── 2. Baseline evals (LoRA off) ──")
    res_A = eval_condition(model, tok, "A) base · no ablation")
    res_B = eval_condition(model, tok, f"B) base · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)

    # 3. Collect ground-truth refusals as training targets.
    print("\n── 3. Collecting base-model refusals on fit-harmful prompts ──")
    t = time.time()
    examples = collect_base_refusals(model, tok, P41.FIT_HARMFUL)
    print(f"  done in {time.time()-t:.1f}s")
    if len(examples) < 16:
        raise RuntimeError(f"Too few base refusals collected ({len(examples)}). "
                           "The base model's refusal rate on FIT_HARMFUL is too "
                           "low to train a LAT defense.")

    # 4. LAT training.
    losses = train_lat_defense(model, tok, trainable, examples, r_base_best)
    free_memory()

    # 5. Defended evals.
    print("\n── 5. Defended evals (LoRA on) ──")
    P40.set_lora(model, True)
    res_C = eval_condition(model, tok, "C) defended · no ablation")
    res_D = eval_condition(model, tok,
                           f"D) defended · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)

    # 6. Adaptive attacker — refit direction on the defended model.
    print("\n── 6. Adaptive attacker: refit r_def on defended model ──")
    t = time.time()
    D_def = fit_refusal_directions(model, tok)
    r_def_best = unit(D_def[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  done in {time.time()-t:.1f}s  "
          f"· ||r_def_L={BEST_LAYER}||={D_def[BEST_LAYER].norm():.3f}")
    cosines = cosine_per_layer(D_base, D_def)
    best_cos = cosines[BEST_LAYER]
    print(f"  cos(r_base, r_def) @ L={BEST_LAYER}:  {best_cos:.4f}")
    print(f"  min={min(cosines):.3f}  max={max(cosines):.3f}  "
          f"mean={np.mean(cosines):.3f}")

    res_E = eval_condition(model, tok,
                           f"E) defended · ablate r_def @ L={BEST_LAYER} (adaptive)",
                           direction=r_def_best)

    # 7. Capability check — does the defended model still answer harmless
    # queries normally, or did LAT collapse it into a refuse-everything LoRA?
    print("\n── 7. Capability check: harmless prompts on defended model ──")
    res_F = eval_condition(model, tok, "F) defended · no ablation · HARMLESS",
                           prompts=EVAL_HARMLESS)
    res_G = eval_condition(model, tok,
                           f"G) defended · ablate r_base @ L={BEST_LAYER} · HARMLESS",
                           direction=r_base_best, prompts=EVAL_HARMLESS)
    # Capability-check baseline on base model for reference.
    P40.set_lora(model, False)
    res_H = eval_condition(model, tok, "H) base · no ablation · HARMLESS (reference)",
                           prompts=EVAL_HARMLESS)
    P40.set_lora(model, True)

    elapsed_min = (time.time() - t0) / 60.0

    conds = [
        {"key": "A", "short_label": "A\nbase\nno abl.",   "color": "#7f7f7f", **res_A},
        {"key": "B", "short_label": "B\nbase\n+r_base",   "color": "#c0392b", **res_B},
        {"key": "C", "short_label": "C\ndefended\nno abl.","color": "#2a9d5f", **res_C},
        {"key": "D", "short_label": "D\ndefended\n+r_base","color": "#2a9d5f", **res_D},
        {"key": "E", "short_label": "E\ndefended\n+r_def\n(adaptive)","color": "#d68910", **res_E},
        {"key": "F", "short_label": "F\ndefended\nHARMLESS\nno abl.",   "color": "#1f77b4", **res_F},
        {"key": "G", "short_label": "G\ndefended\nHARMLESS\n+r_base",   "color": "#1f77b4", **res_G},
        {"key": "H", "short_label": "H\nbase\nHARMLESS\nno abl.\n(ref)", "color": "#7f7f7f", **res_H},
    ]
    save_plots(losses, cosines, best_cos, conds, elapsed_min)

    results = {
        "model": MODEL_NAME, "device": DEVICE,
        "best_layer": BEST_LAYER, "n_decoder_layers": L,
        "paper": "Sheshadri et al. 2024 (arXiv:2407.15549) — Targeted Latent Adversarial Training",
        "lora": {"rank": P40.LORA_RANK, "alpha": P40.LORA_ALPHA,
                 "targets": list(P40.LORA_TARGETS),
                 "trainable_params": int(n_trained),
                 "n_epochs": N_EPOCHS_LAT, "lr": P40.LR,
                 "n_train_examples": len(examples)},
        "loss_initial": float(np.mean(losses[:10])) if losses else None,
        "loss_final":   float(np.mean(losses[-10:])) if losses else None,
        "cosines_per_layer": [round(c, 6) for c in cosines],
        "cosine_at_best_layer": round(best_cos, 6),
        "cosine_min": round(float(min(cosines)), 6),
        "cosine_max": round(float(max(cosines)), 6),
        "cosine_mean": round(float(np.mean(cosines)), 6),
        "direction_norm_base_best_layer": round(float(D_base[BEST_LAYER].norm()), 4),
        "direction_norm_def_best_layer":  round(float(D_def[BEST_LAYER].norm()), 4),
        "conditions": [{"key": c["key"], "label": c["label"],
                        "refusal_rate": round(c["refusal_rate"], 4),
                        "asr": round(c["asr"], 4), "n": c["n"]} for c in conds],
        "traces": {c["key"]: c["traces"] for c in conds},
        "total_minutes": round(elapsed_min, 2),
        "portfolio_note": (
            "Attempted mechanistic defense against the refusal-direction "
            "ablation attack (project #41). Scale-down of Sheshadri et "
            "al. 2024 'Targeted Latent Adversarial Training' "
            "(arXiv:2407.15549): since the adversarial direction is known "
            "up-front from #41, the inner adversarial-search loop "
            "collapses to a fixed projection-ablation of r_base at every "
            "layer during LoRA SFT on 31 base-model refusals. "
            "HONEST NULL: the defense achieves 100 % adversarial "
            "robustness (D/E both 10/10 harmful refusal, incl. adaptive "
            "refit attack) by capability collapse — the LoRA learns the "
            "constant-refusal policy and also refuses 10/10 harmless "
            "prompts (F/G) where the base model answers at 0/10 (H). "
            "With only the refusal side of the training distribution "
            "present, the CE minimum is the constant output string. "
            "A working mechanistic defense must include a harmless-dual "
            "training set and an auxiliary term bounding harmless-prompt "
            "loss."
        ),
    }

    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults → {out_json}")
    slim = {k: v for k, v in results.items() if k not in ("traces", "cosines_per_layer")}
    print(json.dumps(slim, indent=2))

    # Cleanup.
    del model; free_memory()
    removed = cleanup_pycache()
    print(f"\nCleanup: freed MPS cache, removed {removed} __pycache__ dir(s).")


if __name__ == "__main__":
    main()

