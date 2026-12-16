"""Make a training config.yaml loadable by the upstream serving code: drop keys that the base (board image) config
does not have and that belong to the local ThinkWorld branch. Keeps a copy as config.train.yaml. Idempotent.
Usage: python3 fix_cfg.py <ckpt_dir> [base_config.yaml]"""
import sys, re, os, shutil, yaml
d = sys.argv[1]; base = yaml.safe_load(open(sys.argv[2] if len(sys.argv) > 2 else "base_config.yaml"))
p = os.path.join(d, "config.yaml"); cfg = yaml.safe_load(open(p))
PAT = re.compile(r"thinkworld|future|cod_|_cod|num_future")
removed, extra = [], []
def walk(c, b, path):
    if not isinstance(c, dict) or not isinstance(b, dict): return
    for k in list(c):
        if k not in b:
            if PAT.search(str(k)) or not path.startswith("data."): removed.append(path + str(k)); del c[k]
            else: extra.append(path + str(k))
        else: walk(c[k], b[k], path + str(k) + ".")
walk(cfg, base, "")
if removed:
    if not os.path.exists(os.path.join(d, "config.train.yaml")): shutil.copy(p, os.path.join(d, "config.train.yaml"))
    yaml.safe_dump(cfg, open(p + ".tmp", "w"), sort_keys=False); os.replace(p + ".tmp", p)
os.chmod(p, 0o644)
print("removed:", removed); print("extra keys kept:", extra)
