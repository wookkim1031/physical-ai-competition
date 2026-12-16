"""Convert the 20 GB fp32 MolmoBot-DROID model.pt to a bf16 copy (~10 GB).

The repo loads model.pt with torch.load(map_location="cpu") and no mmap, which needs 20 GB of RAM.
We memory-map the fp32 file, cast each floating tensor to bf16 and save a new checkpoint directory
with the same config.yaml so the stock loader (load_model_state_unsharded) can read it.
"""
import argparse, shutil, time
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument("src", type=Path)
p.add_argument("dst", type=Path)
a = p.parse_args()

a.dst.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
sd = torch.load(a.src / "model.pt", map_location="cpu", weights_only=True, mmap=True)
n_params = 0; n_tensors = 0; dtypes = {}
out = {}
for k, v in sd.items():
    if torch.is_tensor(v):
        dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1
        n_tensors += 1; n_params += v.numel()
        out[k] = v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.clone()
    else:
        out[k] = v
print(f"tensors={n_tensors} params={n_params/1e9:.3f}B src dtypes={dtypes} read in {time.perf_counter()-t0:.0f}s")
torch.save(out, a.dst / "model.pt")
shutil.copy(a.src / "config.yaml", a.dst / "config.yaml")
sz = (a.dst / "model.pt").stat().st_size / 1e9
print(f"wrote {a.dst/'model.pt'} ({sz:.2f} GB) in {time.perf_counter()-t0:.0f}s total")
