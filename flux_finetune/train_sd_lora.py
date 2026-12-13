#!/usr/bin/env python3
"""LoRA fine-tune of the step-distilled FP8r FLUX 3 Action DROID policy (variants/sd-fp8r) that keeps its
one-step, FP8r serving path.

Why custom: the board image serves `sd-fp8r` (one Cosmos-UniPC step, guidance distilled, FP8r weights). The
released LoRA/fine-tune recipes start from the multi-step BF16 policy, whose serving cost (4 steps x CFG) does
not fit the board. Here:
  1. the FP8r weights are dequantized (q * row_scale) into the trainable BF16 reference DiT;
  2. LoRA adapters are added to every Linear inside the transformer blocks;
  3. training runs exactly the serving computation: clean observation latent + state as conditioning, video
     and action tokens pure noise, ONE forward at the sampler's single tick, x0 = x_t - sigma * v; the loss is
     the MSE between that x0 and the demo's 32 actions (action tokens only, in model units);
  4. export merges the LoRA into the BF16 weights and re-quantizes them rowwise to FP8r with the package's own
     quantizer; untouched weights come out bit-identical. The output is a drop-in `sd-fp8r` package directory.

Modes:
  parity  check dequantized BF16 one-step == released FP8r policy, and report demo action error (no training)
  train   train LoRA, save adapters every --save-every steps and at the end
  export  merge an adapter file into the package and write a new FP8r package
  eval    action error of base or adapter on episodes (offline, first-chunk joint error)

Data: directories made by convert_h5.py (meta.json, arrays.npz, <cam>.jpg.bin/.idx.npy).
Runs in the flux_action environment (torch >= 2.7, torchvision, safetensors).
"""
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torchvision.io import decode_jpeg

from flux_action.config import PolicyConfig
from flux_action.policy import FluxActionPolicy
from flux_action.processing import packing
from flux_action.inference import sampling
from flux_action.models.positional import batched_prc_action, batched_prc_vid, times_to_ids
from flux_action.models.text_encoder import VEC_DIM
from flux_action.models.transformer_inf_fp8r import _is_native_fp8r_weight, _quantize_fp8r
from flux_action.training.distributed import apply_activation_checkpointing, dit_blocks

log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
CAM_KEYS = ("images.wrist", "images.left", "images.right")


# ------------------------------------------------------------------ data
class Episode:
    def __init__(self, d: Path, cam_map: dict[str, str]):
        self.dir, self.meta = d, json.loads((d / "meta.json").read_text())
        a = np.load(d / "arrays.npz")
        self.state, self.action, self.n = a["state"], a["action"], int(self.meta["n"])
        self.cams = {k: (np.load(d / f"{src}.idx.npy"), d / f"{src}.jpg.bin") for k, src in cam_map.items()}
        self._blobs = {}

    def frame(self, key: str, i: int) -> torch.Tensor:
        idx, path = self.cams[key]
        if key not in self._blobs:
            self._blobs[key] = path.read_bytes()
        b = self._blobs[key][idx[i]:idx[i + 1]]
        return decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8))  # (3, H, W) uint8

    def window(self, s: int, chunk: int):
        """Observation at s (3 cams), state at s, the applied commands s .. s+chunk-1 (padded with the last)."""
        idx = np.minimum(np.arange(s, s + chunk), self.n - 1)
        return ({k: self.frame(k, s) for k in CAM_KEYS}, torch.from_numpy(self.state[s]),
                torch.from_numpy(self.action[idx]), self.meta["instruction"])


def load_episodes(roots, cam_map):
    eps = []
    for r in roots:
        for m in sorted(Path(r).rglob("meta.json")):
            eps.append(Episode(m.parent, cam_map))
    return eps


# ------------------------------------------------------------------ model
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features, device=dev) / math.sqrt(base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    @property
    def weight(self):  # code that reads .weight directly would bypass the adapter: fail loudly instead
        raise AttributeError("LoRALinear.weight accessed directly")

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.lora_A.T) @ self.lora_B.T * self.scale).to(y.dtype)

    def delta(self) -> torch.Tensor:
        return (self.lora_B.float() @ self.lora_A.float()) * self.scale


def load_trainable(pkg: Path, device) -> tuple[FluxActionPolicy, dict]:
    cfg = PolicyConfig(**json.loads((pkg / "config.json").read_text()))
    assert cfg.quantization == "fp8r" and cfg.num_inference_steps == 1, "expects the sd-fp8r package"
    cfg.quantization, cfg.compile_model, cfg.augment = None, False, False
    policy = FluxActionPolicy(cfg, _restore=True)
    raw = load_file(str(pkg / "model.safetensors"))
    deq = {}
    for k, v in raw.items():
        if k.endswith(".weight_scale"):
            continue
        if v.dtype == torch.float8_e4m3fn:
            s = raw[k.removesuffix(".weight") + ".weight_scale"]
            v = (v.float().reshape(v.shape[0], -1) * s[:, None]).reshape(v.shape).to(torch.bfloat16)
        deq[k] = v
    missing, unexpected = policy.load_state_dict(deq, strict=False, assign=True)
    log(f"dequantized load: {len(deq)} tensors, missing {len(missing)} {missing[:5]}, unexpected {len(unexpected)} {unexpected[:5]}")
    assert not missing, "trainable DiT lacks weights from the package"
    policy = policy.to(device)
    policy.requires_grad_(False)
    return policy, raw


def add_lora(policy, rank, alpha) -> dict[str, LoRALinear]:
    """LoRA on every native-FP8r Linear inside the transformer blocks. Returns {state_dict weight name: module}."""
    added = {}
    for blocks, i in list(dit_blocks(policy.dit)):
        block = blocks[i]
        prefix = None
        for name, mod in policy.named_modules():
            if mod is block:
                prefix = name; break
        for name, child in list(block.named_modules()):
            for cname, sub in list(child.named_children()):
                full = f"{prefix}.{name}.{cname}".replace("..", ".") if name else f"{prefix}.{cname}"
                if isinstance(sub, nn.Linear) and _is_native_fp8r_weight(full.removeprefix("dit.") + ".weight"):
                    lora = LoRALinear(sub, rank, alpha)
                    setattr(child, cname, lora)
                    added[full + ".weight"] = lora
    log(f"LoRA rank {rank} on {len(added)} linears, {sum(p.numel() for m in added.values() for p in (m.lora_A, m.lora_B)) / 1e6:.1f} M params")
    return added


def observation(policy, cams: dict, state: torch.Tensor, aug_gen=None):
    """Conditioning tensors exactly as serving builds them (single observed frame)."""
    batch = {k: v[None, None] for k, v in cams.items()}  # (1, 1, 3, H, W)
    c = policy._cameras(batch)[0]  # (n_cams, 1, 3, 360, 640)
    aug = packing.sample_augmentation(aug_gen, camera_hw=tuple(c.shape[-2:])) if aug_gen is not None else None
    canvas = packing.materialize_video(c, aug, policy.device, layout=policy.config.camera_layout,
                                       canvas_hw=policy.config.canvas_hw)
    st = policy._flip(state.float()[None]).to(policy.device)
    with torch.no_grad():
        return policy._encode_canvas(canvas, st)


def one_step(policy, cond, caption: str, seed: int):
    """One conditional DiT pass from pure noise -> x0 of the action tokens (1, K, D) in model units (fp32)."""
    cfg, m, mdt = policy.config, policy.modality, policy.dtype_
    ak, ck = f"x_{m}", f"x_{m}_cond"
    dev = policy.device
    n_pred = packing.latent_frames(cfg.window_frames) - 1
    rng = torch.Generator().manual_seed(seed)
    video_noise = torch.randn(1, packing.LATENT_CHANNELS, n_pred, *cfg.latent_hw, generator=rng)
    x_video, x_video_ids = batched_prc_vid(video_noise, packing.video_time_ids(n_pred, 1, 1, fps=cfg.fps))
    times = packing.default_action_times(1, cfg.chunk_size, cfg.fps)
    action_noise = torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng)
    x_action, x_action_ids = batched_prc_action(action_noise, times_to_ids(times))
    sigmas, ticks = sampling.cosmos_unipc_schedule(1, cfg.sampler_shift, 1000)
    tick = ticks[0]
    t = float(tick) / 1000.0 if isinstance(tick, torch.Tensor) and not tick.is_floating_point() else float(tick)
    sigma = float(sigmas[0])
    samples = {"x_video": x_video.to(dev), ak: x_action.to(dev)}
    with torch.no_grad():
        ctx, ctx_ids = policy._context(caption, dev)
    out = policy.dit(
        **{k: v.to(mdt) for k, v in samples.items()},
        x_video_ids=x_video_ids.to(dev), **{f"{ak}_ids": x_action_ids.to(dev)},
        x_video_cond=cond["x_video_cond"].to(dev, mdt), x_video_cond_ids=cond["x_video_cond_ids"].to(dev),
        x_video_cond_timesteps=torch.zeros(1, cond["x_video_cond"].shape[1], device=dev),
        **{ck: cond[ck].to(dev, mdt), f"{ck}_ids": cond[f"{ck}_ids"].to(dev),
           f"{ck}_timesteps": torch.zeros(1, cond[ck].shape[1], device=dev)},
        vector=torch.zeros(1, VEC_DIM, device=dev, dtype=mdt),
        x_video_timesteps=torch.full((1, x_video.shape[1]), t, device=dev),
        **{f"{ak}_timesteps": torch.full((1, cfg.chunk_size), t, device=dev)},
        ctx=ctx, ctx_ids=ctx_ids, timesteps_ctx=torch.zeros(ctx.shape[:2], device=dev),
    )
    return samples[ak].float() - sigma * out[ak].float(), times


def action_tokens(policy, actions: torch.Tensor, times):
    """Demo commands (K, D) in dataset units -> target action tokens (1, K, D) in model units."""
    a = policy._flip(actions.float()[None]) * policy.config.action_scale  # (1, K, D)
    tok, _ = batched_prc_action(a.transpose(1, 2), times_to_ids(times))
    return tok.to(policy.device).float()


def tokens_to_actions(policy, tok):
    return policy._flip(tok[0] / policy.config.action_scale)  # (K, D) dataset units


# ------------------------------------------------------------------ modes
def sample_window(eps, rng, chunk):
    ep = eps[rng.randrange(len(eps))]
    s = rng.randrange(0, max(1, ep.n - 8))  # windows may run past the end: commands padded with the last
    return ep, s


def eval_error(policy, eps, chunk, n_windows=64, seed=123):
    rng = random.Random(seed); errs, gerrs = [], []
    with torch.no_grad():
        for w in range(n_windows):
            ep, s = sample_window(eps, rng, chunk)
            cams, st, act, cap = ep.window(s, chunk)
            cond = observation(policy, cams, st)
            x0, times = one_step(policy, cond, cap, seed=w)
            pred = tokens_to_actions(policy, x0).cpu()
            k = min(16, ep.n - s)
            errs.append((pred[:k, :7] - act[:k, :7]).abs().mean().item())
            gerrs.append((pred[:k, 7] - act[:k, 7]).abs().mean().item())
    return float(np.mean(errs)), float(np.mean(gerrs))


def mode_parity(a, policy, eps):
    log("reference one-step (dequantized BF16) vs released FP8r prepared policy")
    ref = FluxActionPolicy.from_pretrained(a.policy, device=policy.device)
    ref.prepare_inference(compile=False)
    chunk = policy.config.chunk_size
    rng = random.Random(0)
    dm, dd = [], []
    for w in range(8):
        ep, s = sample_window(eps, rng, chunk)
        cams, st, act, cap = ep.window(s, chunk)
        cond = observation(policy, cams, st)
        with torch.no_grad():
            x0, _ = one_step(policy, cond, cap, seed=w)
            mine = tokens_to_actions(policy, x0).cpu()
            theirs = ref._flip(ref._sample(cond, cap, seed=w)[None])[0].cpu()  # same noise draws (same seed)
        log(f"window {w} {ep.meta['task']} s={s}: |mine-fp8r| joints {(mine[:, :7] - theirs[:, :7]).abs().max():.4f} rad max, "
            f"grip {(mine[:, 7] - theirs[:, 7]).abs().max():.3f}; first16 MEAN joints |mine-fp8r| {(mine[:16, :7] - theirs[:16, :7]).abs().mean():.4f} "
            f"|mine-demo| {(mine[:16, :7] - act[:16, :7]).abs().mean():.4f} |fp8r-demo| {(theirs[:16, :7] - act[:16, :7]).abs().mean():.4f}")
        dm.append((mine[:16, :7] - theirs[:16, :7]).abs().mean().item()); dd.append((theirs[:16, :7] - act[:16, :7]).abs().mean().item())
    log(f"PARITY first16 mean joints over 8 windows: |mine-fp8r| {np.mean(dm):.4f} rad vs |fp8r-demo| {np.mean(dd):.4f} rad")
    del ref; torch.cuda.empty_cache()
    j, g = eval_error(policy, eps, chunk)
    log(f"BASE offline error (64 windows, first 16 steps): joints {j:.4f} rad, gripper {g:.3f}")


def mode_train(a, policy, eps, val_eps):
    loras = add_lora(policy, a.rank, a.alpha)
    if a.ckpt_blocks:
        apply_activation_checkpointing(policy.dit)
    params = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    chunk, rng = policy.config.chunk_size, random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "train_args.json").write_text(json.dumps(vars(a), indent=1))
    if val_eps:
        log("val before:", eval_error(policy, val_eps, chunk, a.val_windows))
    policy.train(); t0 = time.time(); run = []
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / max(1, a.warmup))
        for gr in opt.param_groups:
            gr["lr"] = lr
        loss_acc = 0.0
        for micro in range(a.accum):
            ep, s = sample_window(eps, rng, chunk)
            cams, st, act, cap = ep.window(s, chunk)
            gen = torch.Generator().manual_seed(rng.randrange(1 << 30)) if a.augment else None
            cond = observation(policy, cams, st, gen)
            x0, times = one_step(policy, cond, cap, seed=rng.randrange(1 << 30))
            tgt = action_tokens(policy, act, times)
            w = torch.ones(policy.config.action_dim, device=x0.device); w[-1] = a.grip_weight
            loss = (((x0 - tgt) ** 2) * w).mean() / a.accum
            loss.backward(); loss_acc += loss.item()
        if step == 1:
            nograd = [n for n, m in loras.items() if m.lora_B.grad is None]
            assert not nograd, f"{len(nograd)} LoRA modules got no gradient, e.g. {nograd[:3]}"
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        run.append(loss_acc)
        if step % a.log_every == 0:
            log(f"step {step}/{a.steps} loss {np.mean(run[-a.log_every:]):.5f} lr {lr:.2e} "
                f"{(time.time() - t0) / step:.2f} s/step mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        if step % a.save_every == 0 or step == a.steps:
            save_adapter(loras, out / f"adapter-{step:06d}.safetensors", a)
            if val_eps:
                policy.eval(); log(f"val step {step}:", eval_error(policy, val_eps, chunk, a.val_windows)); policy.train()


def save_adapter(loras, path, a):
    t = {}
    for n, m in loras.items():
        t[n + ".lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        t[n + ".lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    save_file(t, str(path), metadata={"rank": str(a.rank), "alpha": str(a.alpha)})
    log("saved", path)


def load_adapter(policy, path):
    t = load_file(str(path))
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        md = f.metadata()
    loras = add_lora(policy, int(md["rank"]), float(md["alpha"]))
    for n, m in loras.items():
        m.lora_A.data.copy_(t[n + ".lora_A"]); m.lora_B.data.copy_(t[n + ".lora_B"])
    assert len(t) == 2 * len(loras), "adapter/module mismatch"
    return loras


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def mode_export(a, policy, raw):
    loras = load_adapter(policy, a.adapter)
    new = dict(raw); changed = 0
    for n, m in loras.items():
        key = n  # e.g. dit.single_blocks.3.linear1.weight
        assert key in raw and raw[key].dtype == torch.float8_e4m3fn, key
        w = (raw[key].float().reshape(raw[key].shape[0], -1) * raw[key.removesuffix(".weight") + ".weight_scale"][:, None]).reshape(raw[key].shape)
        merged = (w + m.delta().to(w.device).reshape(w.shape)).to(torch.bfloat16).contiguous()
        q, s = _quantize_fp8r(merged)
        new[key], new[key.removesuffix(".weight") + ".weight_scale"] = q.contiguous(), s.contiguous()
        changed += 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pkg = Path(a.policy)
    for f in pkg.iterdir():
        if f.name not in ("model.safetensors", "manifest.json"):
            shutil.copy2(f, out / f.name)
    save_file({k: v.cpu().contiguous() for k, v in new.items()}, str(out / "model.safetensors"))
    man = json.loads((pkg / "manifest.json").read_text())
    man["sha256"] = {"config.json": sha(out / "config.json"), "model.safetensors": sha(out / "model.safetensors")}
    man["joki_lora"] = {"adapter": str(a.adapter), "merged_linears": changed}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    log(f"exported {out}: {changed} linears merged and re-quantized")
    # check: the export loads with the released loader
    pol = FluxActionPolicy.from_pretrained(str(out), device=policy.device); pol.prepare_inference(compile=False)
    log("export loads with FluxActionPolicy.from_pretrained + prepare_inference: OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["parity", "train", "export", "eval"])
    p.add_argument("--policy", required=True, help="sd-fp8r package dir")
    p.add_argument("--data", nargs="*", default=[])
    p.add_argument("--val-data", nargs="*", default=[])
    p.add_argument("--cam-map", default="images.wrist=wrist_cam,images.left=over_shoulder_left_camera,images.right=over_shoulder_right_camera")
    p.add_argument("--out", default="outputs/sd_lora")
    p.add_argument("--adapter")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--grip-weight", type=float, default=2.0)
    p.add_argument("--augment", type=int, default=1)
    p.add_argument("--ckpt-blocks", type=int, default=0)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-windows", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=0, help="without --val-data: hold out every Nth episode for validation")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    cam_map = dict(x.split("=", 1) for x in a.cam_map.split(","))
    policy, raw = load_trainable(Path(a.policy), dev)
    eps = load_episodes(a.data, cam_map)
    val = load_episodes(a.val_data, cam_map)
    if not val and a.val_every > 0:
        val = eps[::a.val_every]; eps = [e for i, e in enumerate(eps) if i % a.val_every]
    log(f"{len(eps)} train episodes ({sum(e.n for e in eps)} frames), {len(val)} val episodes")
    if a.mode == "parity":
        mode_parity(a, policy, eps)
    elif a.mode == "train":
        mode_train(a, policy, eps, val)
    elif a.mode == "export":
        mode_export(a, policy, raw)
    elif a.mode == "eval":
        if a.adapter:
            load_adapter(policy, a.adapter)
        policy.eval(); log("offline error:", eval_error(policy, val or eps, policy.config.chunk_size, a.val_windows))


if __name__ == "__main__":
    main()
