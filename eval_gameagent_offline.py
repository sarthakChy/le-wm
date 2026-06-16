"""Offline planning evaluation for GameAgent + LeWM.

Usage
-----
python eval_gameagent_offline.py \\
    --checkpoint <run_name_or_path> \\
    --dataset    $STABLEWM_HOME/datasets/gameagent.h5 \\
    --vocab-path /path/to/action_vocab.json \\
    --candidate-actions candidates/gameagent_actions.txt \\
    --num-samples 64 \\
    --history-size 3 \\
    --goal-offset 25

For a smoke test add --num-samples 8 --device cpu.

Design notes
------------
* Uses the direct encode() + predict() path — NOT rollout().
  rollout() expects [B, S, T, action_dim] which requires a 4-D reshape and is
  harder to reason about for greedy one-step planning. The direct path is
  simpler and sufficient for v1 evaluation.
* Candidate actions are encoded once per evaluation sample, then scored by
  MSE distance between the predicted embedding and the goal embedding.
* Wandb logging is optional (disabled by default for offline eval).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline greedy planning eval for GameAgent LeWM checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pkl checkpoint saved by SaveCkptCallback, "
                        "or a run-name under $STABLEWM_HOME/checkpoints/<name>/.")
    p.add_argument("--dataset", required=True,
                   help="Path to gameagent.h5 (or directory containing it).")
    p.add_argument("--vocab-path", required=True,
                   help="Path to action_vocab.json.")
    p.add_argument("--candidate-actions", default=None,
                   help="Path to a text file with one action string per line. "
                        "If omitted, uses a built-in set of common no-op / "
                        "directional actions.")
    p.add_argument("--num-samples", type=int, default=64,
                   help="Number of (context, goal) pairs to evaluate.")
    p.add_argument("--history-size", type=int, default=3,
                   help="Number of context frames fed to the predictor.")
    p.add_argument("--goal-offset", type=int, default=25,
                   help="Steps ahead to treat as the goal frame.")
    p.add_argument("--max-action-tokens", type=int, default=128,
                   help="Must match the value used during HDF5 conversion.")
    p.add_argument("--device", default="cuda",
                   help="torch device string (cuda / cpu).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=16,
                   help="Number of candidate actions to score in one forward pass.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_tokenizer(vocab_path: str):
    # Allow running from any working directory
    repo_root = Path(__file__).parent.parent / "GameAgent" / "data_processing"
    if repo_root.exists():
        sys.path.insert(0, str(repo_root))
    # Also try relative path in case le-wm and GameAgent are siblings
    sibling = Path(__file__).parent.parent / "GameAgent" / "data_processing"
    if sibling.exists() and str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))

    from vjepa2_dataset import ActionTokenizer  # type: ignore
    return ActionTokenizer.load(vocab_path)


def _load_checkpoint(ckpt_path_or_name: str, device: torch.device):
    """Load JEPA model from a .pkl SaveCkptCallback checkpoint."""
    import os
    import pickle

    path = Path(ckpt_path_or_name)

    # If given a run name, look under STABLEWM_HOME/checkpoints/<name>/
    if not path.exists():
        base = os.environ.get("STABLEWM_HOME", ".")
        candidates = [
            Path(base) / "checkpoints" / ckpt_path_or_name / "lewm_gameagent.pkl",
            Path(base) / "checkpoints" / ckpt_path_or_name / "lewm.pkl",
            Path(base) / "checkpoints" / ckpt_path_or_name,
        ]
        for c in candidates:
            if c.exists():
                path = c
                break
        else:
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path_or_name}\n"
                f"Searched: {candidates}"
            )

    print(f"[ckpt] loading from {path}")
    with open(path, "rb") as f:
        model = pickle.load(f)
    model = model.to(device).eval()
    return model


def _load_dataset_direct(dataset_path: str):
    """Load HDF5 dataset for sampling episodes directly (no transform)."""
    import h5py
    return h5py.File(dataset_path, "r", swmr=True)


def _encode_candidates(
    tokenizer,
    candidate_texts: list[str],
    max_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode a list of action strings to [N_cand, max_tokens] int64."""
    ids = []
    for text in candidate_texts:
        t = tokenizer.encode(text, max_length=max_tokens, pad_to_max_length=True)
        ids.append(t)
    return torch.stack(ids, dim=0).to(device)  # [N_cand, L]


def _decode_image_to_tensor(pixel_hwc: np.ndarray, img_size: int = 224) -> torch.Tensor:
    """Convert HWC uint8 numpy to CHW float32 tensor in [0,1]."""
    from PIL import Image
    import io
    img = Image.fromarray(pixel_hwc).convert("RGB")
    if img.size != (img_size, img_size):
        img = img.resize((img_size, img_size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # CHW


def _default_candidate_actions() -> list[str]:
    """Minimal built-in candidate set covering common game actions."""
    return [
        "0 0 0 ;  ;  ;  ;  ;  ;",           # no-op
        "5 0 0 ;  ;  ;  ;  ;  ;",            # move right
        "-5 0 0 ;  ;  ;  ;  ;  ;",           # move left
        "0 5 0 ;  ;  ;  ;  ;  ;",            # move down
        "0 -5 0 ;  ;  ;  ;  ;  ;",           # move up
        "0 0 0 ; w ;  ;  ;  ;  ;",           # hold W
        "0 0 0 ; s ;  ;  ;  ;  ;",           # hold S
        "0 0 0 ; a ;  ;  ;  ;  ;",           # hold A
        "0 0 0 ; d ;  ;  ;  ;  ;",           # hold D
        "0 0 0 ; w, a ;  ;  ;  ;  ;",        # W+A
        "0 0 0 ; w, d ;  ;  ;  ;  ;",        # W+D
        "0 0 0 ; space ;  ;  ;  ;  ;",       # space
        "5 5 0 ; w ;  ;  ;  ;  ;",           # look right+forward
        "-5 5 0 ; w ;  ;  ;  ;  ;",          # look left+forward
        "0 0 0 ; left ;  ;  ;  ;  ;",        # left arrow
        "0 0 0 ; right ;  ;  ;  ;  ;",       # right arrow
    ]


# ---------------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------------

def _sample_eval_pairs(
    h5: "h5py.File",  # type: ignore
    num_samples: int,
    history_size: int,
    goal_offset: int,
    rng: random.Random,
) -> list[dict]:
    """Sample (start_ep, start_step) pairs for evaluation."""
    ep_len = h5["ep_len"][:]
    ep_offset = h5["ep_offset"][:]
    n_episodes = len(ep_len)

    pairs = []
    attempts = 0
    max_attempts = num_samples * 200

    while len(pairs) < num_samples and attempts < max_attempts:
        attempts += 1
        ep_idx = rng.randrange(n_episodes)
        length = int(ep_len[ep_idx])
        min_start = 0
        # Need: start ... start+history_size-1 (context) + goal_offset more steps
        max_start = length - history_size - goal_offset
        if max_start < 0:
            continue
        start = rng.randint(min_start, max_start)
        pairs.append({
            "ep_idx": ep_idx,
            "start": start,
            "ep_offset": int(ep_offset[ep_idx]),
        })

    if len(pairs) < num_samples:
        print(
            f"[warn] only found {len(pairs)}/{num_samples} valid pairs "
            f"(episodes may be too short for history_size={history_size} + "
            f"goal_offset={goal_offset})"
        )
    return pairs


@torch.no_grad()
def _score_one_sample(
    model,
    h5: "h5py.File",  # type: ignore
    pair: dict,
    candidate_tokens: torch.Tensor,  # [N_cand, L]
    history_size: int,
    goal_offset: int,
    device: torch.device,
    batch_size: int,
) -> dict:
    """Score all candidates for one (context, goal) pair.

    Returns dict with keys: selected_idx, selected_dist, random_dist, noop_dist,
    all_dists.
    """
    ep_offset = pair["ep_offset"]
    start = pair["start"]

    # Load context frames: [history_size, H, W, C] uint8
    ctx_start = ep_offset + start
    ctx_end = ctx_start + history_size
    ctx_pixels_np = h5["pixels"][ctx_start:ctx_end]  # [T, H, W, C]

    # Load goal frame: [H, W, C] uint8
    goal_row = ep_offset + start + history_size + goal_offset - 1
    goal_pixel_np = h5["pixels"][goal_row]           # [H, W, C]

    # --- load context actions for those history_size steps ---
    # We use the actions that *actually happened* as context conditioning.
    ctx_actions_np = h5["action"][ctx_start:ctx_end]  # [T, L]

    # Convert to tensors
    ctx_pixels = torch.stack([
        _decode_image_to_tensor(ctx_pixels_np[t]) for t in range(history_size)
    ], dim=0).unsqueeze(0).to(device)  # [1, T, C, H, W]

    goal_pixel = _decode_image_to_tensor(goal_pixel_np).unsqueeze(0).unsqueeze(0).to(device)
    # [1, 1, C, H, W]

    ctx_actions = torch.from_numpy(ctx_actions_np).long().unsqueeze(0).to(device)
    # [1, T, L]

    # --- Encode context ---
    ctx_batch = {"pixels": ctx_pixels, "action": ctx_actions}
    ctx_out = model.encode(ctx_batch)
    ctx_emb = ctx_out["emb"]         # [1, T, D]
    ctx_act_emb = ctx_out["act_emb"] # [1, T, D]

    # --- Encode goal frame ---
    goal_batch = {"pixels": goal_pixel}
    goal_out = model.encode(goal_batch)
    goal_emb = goal_out["emb"][:, 0, :]  # [1, D]

    # --- Predict next embedding for each candidate action ---
    n_cand = candidate_tokens.shape[0]
    all_dists = []

    for batch_start in range(0, n_cand, batch_size):
        cand_batch = candidate_tokens[batch_start:batch_start + batch_size]  # [B_c, L]
        B_c = cand_batch.shape[0]

        # Expand context across candidates: [B_c, T, D]
        ctx_emb_exp = ctx_emb.expand(B_c, -1, -1)
        ctx_act_emb_exp = ctx_act_emb.expand(B_c, -1, -1)

        # Encode candidate actions: [B_c, 1, L] → [B_c, 1, D]
        cand_unsq = cand_batch.unsqueeze(1)  # [B_c, 1, L]
        cand_act_emb = model.action_encoder(cand_unsq)  # [B_c, 1, D]

        # Concatenate: context acts + candidate act → [B_c, T+1, D]
        all_act_emb = torch.cat([ctx_act_emb_exp, cand_act_emb], dim=1)

        # Predict: feed context emb with all actions, take last prediction
        # The predictor sees T embeddings and T+1 actions; we truncate to T.
        pred = model.predict(ctx_emb_exp, all_act_emb[:, :history_size, :])
        # pred: [B_c, T, D] — take the last step's prediction
        pred_last = pred[:, -1, :]  # [B_c, D]

        # MSE distance to goal
        goal_exp = goal_emb.expand(B_c, -1)  # [B_c, D]
        dists = (pred_last - goal_exp).pow(2).sum(dim=-1)  # [B_c]
        all_dists.append(dists.cpu())

    all_dists = torch.cat(all_dists, dim=0)  # [N_cand]

    selected_idx = int(all_dists.argmin().item())
    selected_dist = float(all_dists[selected_idx].item())
    noop_dist = float(all_dists[0].item())  # no-op is always index 0
    random_idx = random.randrange(n_cand)
    random_dist = float(all_dists[random_idx].item())

    return {
        "selected_idx": selected_idx,
        "selected_dist": selected_dist,
        "noop_dist": noop_dist,
        "random_dist": random_dist,
        "all_dists": all_dists.numpy(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"[eval] device={device}  seed={args.seed}")

    # Note: wandb is intentionally disabled for offline eval.
    # If you want wandb logging during eval, add: logger = WandbLogger(...)

    # --- Load tokenizer ---
    tokenizer = _load_tokenizer(args.vocab_path)
    vocab_size = len(tokenizer.token_to_id)
    print(f"[tokenizer] vocab_size={vocab_size}  pad_id={tokenizer.pad_id}")

    # --- Load candidate actions ---
    if args.candidate_actions:
        cand_path = Path(args.candidate_actions)
        if not cand_path.exists():
            print(f"[error] candidate file not found: {cand_path}", file=sys.stderr)
            sys.exit(1)
        cand_texts = [l.strip() for l in cand_path.read_text().splitlines() if l.strip()]
        print(f"[candidates] loaded {len(cand_texts)} from {cand_path}")
    else:
        cand_texts = _default_candidate_actions()
        print(f"[candidates] using {len(cand_texts)} built-in candidates")

    # No-op must be index 0 for noop_dist reporting to be correct
    if cand_texts[0].strip().split()[0] != "0":
        cand_texts.insert(0, "0 0 0 ;  ;  ;  ;  ;  ;")
        print("[candidates] prepended no-op at index 0")

    candidate_tokens = _encode_candidates(
        tokenizer, cand_texts, args.max_action_tokens, device
    )
    print(f"[candidates] candidate_tokens shape: {candidate_tokens.shape}")

    # --- Load model ---
    model = _load_checkpoint(args.checkpoint, device)
    model.eval()

    # --- Open HDF5 ---
    dataset_path = Path(args.dataset)
    if dataset_path.is_dir():
        candidates_h5 = list(dataset_path.glob("*.h5"))
        if not candidates_h5:
            print(f"[error] no .h5 file found in {dataset_path}", file=sys.stderr)
            sys.exit(1)
        dataset_path = candidates_h5[0]
    print(f"[dataset] {dataset_path}")

    import h5py
    h5 = h5py.File(str(dataset_path), "r", swmr=True)

    # --- Sample eval pairs ---
    pairs = _sample_eval_pairs(h5, args.num_samples, args.history_size, args.goal_offset, rng)
    n_pairs = len(pairs)
    print(f"[eval] evaluating {n_pairs} (context, goal) pairs …")

    # --- Evaluate ---
    all_selected = []
    all_random   = []
    all_noop     = []
    sel_beats_random = 0
    sel_beats_noop   = 0

    for i, pair in enumerate(pairs):
        result = _score_one_sample(
            model=model,
            h5=h5,
            pair=pair,
            candidate_tokens=candidate_tokens,
            history_size=args.history_size,
            goal_offset=args.goal_offset,
            device=device,
            batch_size=args.batch_size,
        )
        all_selected.append(result["selected_dist"])
        all_random.append(result["random_dist"])
        all_noop.append(result["noop_dist"])
        if result["selected_dist"] < result["random_dist"]:
            sel_beats_random += 1
        if result["selected_dist"] < result["noop_dist"]:
            sel_beats_noop += 1

        if (i + 1) % 10 == 0 or i == n_pairs - 1:
            print(
                f"  [{i+1}/{n_pairs}]  "
                f"sel={np.mean(all_selected):.4f}  "
                f"rand={np.mean(all_random):.4f}  "
                f"noop={np.mean(all_noop):.4f}  "
                f"sel>rand={sel_beats_random/(i+1)*100:.1f}%  "
                f"sel>noop={sel_beats_noop/(i+1)*100:.1f}%"
            )

    h5.close()

    # --- Final report ---
    n = len(all_selected)
    print("\n" + "=" * 60)
    print("OFFLINE PLANNING EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Samples evaluated:             {n}")
    print(f"  Candidates per sample:         {len(cand_texts)}")
    print(f"  History size:                  {args.history_size}")
    print(f"  Goal offset:                   {args.goal_offset}")
    print()
    print(f"  Mean selected dist (↓ better): {np.mean(all_selected):.6f}  ± {np.std(all_selected):.6f}")
    print(f"  Mean random dist:              {np.mean(all_random):.6f}  ± {np.std(all_random):.6f}")
    print(f"  Mean no-op dist:               {np.mean(all_noop):.6f}  ± {np.std(all_noop):.6f}")
    print()
    win_r = sel_beats_random / n * 100
    win_n = sel_beats_noop / n * 100
    print(f"  Win rate vs random:            {win_r:.1f}%")
    print(f"  Win rate vs no-op:             {win_n:.1f}%")
    print()

    # Go/no-go gate: selected must beat random AND no-op before live integration
    passes_random = win_r > 50.0
    passes_noop   = win_n > 50.0
    if passes_random and passes_noop:
        print("  ✅ GO — selected beats both random and no-op above chance.")
        print("     Safe to connect planner to live GameAgent loop.")
    else:
        reasons = []
        if not passes_random:
            reasons.append(f"selected does NOT beat random ({win_r:.1f}% ≤ 50%)")
        if not passes_noop:
            reasons.append(f"selected does NOT beat no-op ({win_n:.1f}% ≤ 50%)")
        print(f"  ❌ NO-GO — {'; '.join(reasons)}.")
        print("     Do NOT connect to live agent. Train longer or tune candidates.")
    print("=" * 60)


if __name__ == "__main__":
    main()
