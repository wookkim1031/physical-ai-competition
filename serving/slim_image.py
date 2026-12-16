#!/usr/bin/env python3
"""2026-11-20: board run 7871f6ab1398822c failed with image_too_large: v6e-router holds two 10 GB MolmoBot checkpoints (the old one in the
flattened base layer of v5b-router, the new one in a later layer), so it unpacks to more than the 55 GB limit.
This rewrites, through the registry API (no Docker), every layer of <src_tag> that contains a DROP path so that the path is gone, keeps the
other layers, and pushes the result as <new_tag>. It then prints the unpacked size and file count of the new image (limits: 55 GB, 3.3 M files).
Files that a later layer writes again (the new checkpoint) stay. Auth: a docker config.json given by DOCKER_AUTH_FILE (read, never printed).
Usage: DOCKER_AUTH_FILE=... python3 slim_image.py <src_tag> <new_tag> <workdir>"""
import gzip, hashlib, json, os, sys, tarfile, time, zlib
import requests

REPO = "johankim1031/molmobot-droid"; REG = "https://registry-1.docker.io"
DROP = {"opt/molmobot/ckpt/model.pt"}          # dropped only from layers BEFORE the last layer that holds it
src_tag, new_tag, work = sys.argv[1:4]; os.makedirs(work, exist_ok=True)
BASIC = json.load(open(os.environ["DOCKER_AUTH_FILE"]))["auths"]["https://index.docker.io/v1/"]["auth"]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
def H(extra=None):
    r = requests.get("https://auth.docker.io/token", params={"service": "registry.docker.io", "scope": f"repository:{REPO}:pull,push"},
                     headers={"Authorization": "Basic " + BASIC}, timeout=60); r.raise_for_status()
    h = {"Authorization": "Bearer " + r.json()["token"]}; h.update(extra or {}); return h
url = lambda loc: loc if loc.startswith("http") else REG + loc
class HashW:
    def __init__(s, f): s.f, s.h, s.n = f, hashlib.sha256(), 0
    def write(s, b): s.h.update(b); s.n += len(b); return s.f.write(b) if s.f else len(b)
    def flush(s): s.f and s.f.flush()
class GzStream:  # file-like over an HTTP response body, gunzipped
    def __init__(s, resp): s.it = resp.iter_content(1 << 20); s.d = zlib.decompressobj(16 + zlib.MAX_WBITS); s.buf = b""
    def read(s, n=-1):
        while n < 0 or len(s.buf) < n:
            chunk = next(s.it, None)
            if chunk is None: break
            s.buf += s.d.decompress(chunk)
        out, s.buf = (s.buf, b"") if n < 0 else (s.buf[:n], s.buf[n:]); return out
def layer_stream(dg):
    r = requests.get(f"{REG}/v2/{REPO}/blobs/{dg}", headers=H(), stream=True, timeout=600); r.raise_for_status(); return GzStream(r)
def upload(dg, data=None, path=None, chunk=512 << 20):
    if requests.head(f"{REG}/v2/{REPO}/blobs/{dg}", headers=H(), timeout=60).status_code == 200: log("blob already there", dg[:19]); return
    r = requests.post(f"{REG}/v2/{REPO}/blobs/uploads/", headers=H(), timeout=60); r.raise_for_status(); loc = url(r.headers["Location"])
    if data is not None:
        requests.put(loc, params={"digest": dg}, data=data, headers=H({"Content-Type": "application/octet-stream"}), timeout=300).raise_for_status(); return
    size = os.path.getsize(path); off = 0
    with open(path, "rb") as f:
        while off < size:
            buf = f.read(chunk)
            r = requests.patch(loc, data=buf, timeout=1800, headers=H({"Content-Type": "application/octet-stream",
                               "Content-Range": f"{off}-{off + len(buf) - 1}", "Content-Length": str(len(buf))})); r.raise_for_status()
            loc = url(r.headers["Location"]); off += len(buf); log(f"uploaded {off / 1e9:.1f} / {size / 1e9:.1f} GB")
    requests.put(loc, params={"digest": dg}, headers=H({"Content-Length": "0"}), timeout=300).raise_for_status()

MT = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
r = requests.get(f"{REG}/v2/{REPO}/manifests/{src_tag}", headers=H({"Accept": MT}), timeout=60); r.raise_for_status()
man = r.json(); mt = man.get("mediaType") or r.headers["Content-Type"]
conf = requests.get(f"{REG}/v2/{REPO}/blobs/{man['config']['digest']}", headers=H(), timeout=60).json()
log("source", src_tag, r.headers.get("Docker-Content-Digest"), len(man["layers"]), "layers", round(sum(l["size"] for l in man["layers"]) / 1e9, 1), "GB compressed")

# pass 1: list every layer (names, sizes) to find where the DROP paths live and to measure the unpacked image
files = {}; holders = {p: [] for p in DROP}; whiteouts = 0
for i, l in enumerate(man["layers"]):
    n = b = 0
    with tarfile.open(fileobj=layer_stream(l["digest"]), mode="r|") as tf:
        for m in tf:
            name = m.name.lstrip("./"); n += 1; b += m.size if m.isreg() else 0
            if os.path.basename(name).startswith(".wh."): whiteouts += 1; continue
            files[name] = (i, m.size if m.isreg() else 0)
            if name in DROP: holders[name].append(i)
    log(f"layer {i}: {l['size'] / 1e9:.2f} GB gz, {b / 1e9:.2f} GB unpacked, {n} entries")
log("holders", holders, "whiteouts", whiteouts)
rewrite = sorted({i for p, ls in holders.items() for i in ls[:-1]})   # every holder except the last one
log("layers to rewrite:", rewrite, "| union view after the change:", round(sum(s for _, s in files.values()) / 1e9, 2), "GB in", len(files), "paths")

total_unpacked = 0
for i in rewrite:
    l = man["layers"][i]; out = os.path.join(work, f"layer{i}.tar.gz"); dropped = 0
    with open(out, "wb") as raw:
        gzw = HashW(raw); gz = gzip.GzipFile(fileobj=gzw, mode="wb", compresslevel=1, mtime=0); tw = HashW(gz)
        with tarfile.open(fileobj=layer_stream(l["digest"]), mode="r|") as tin, tarfile.open(fileobj=tw, mode="w|", format=tarfile.PAX_FORMAT) as tout:
            for m in tin:
                if m.name.lstrip("./") in DROP: dropped += m.size; continue
                tout.addfile(m, tin.extractfile(m) if m.isreg() else None)
        gz.close()
    dg, did = "sha256:" + gzw.h.hexdigest(), "sha256:" + tw.h.hexdigest()
    log(f"layer {i} rewritten: dropped {dropped / 1e9:.2f} GB, now {gzw.n / 1e9:.2f} GB gz / {tw.n / 1e9:.2f} GB tar, {dg[:19]}")
    assert dropped > 0
    upload(dg, path=out); os.remove(out)
    man["layers"][i] = dict(l, digest=dg, size=gzw.n); conf["rootfs"]["diff_ids"][i] = did
stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); conf["created"] = stamp
conf.setdefault("history", []).append({"created": stamp, "created_by": f"slim_image.py: {sorted(DROP)} dropped from layers {rewrite}", "empty_layer": True})
cb = json.dumps(conf, separators=(",", ":")).encode(); cdg = "sha256:" + hashlib.sha256(cb).hexdigest(); upload(cdg, data=cb)
man["config"] = dict(man["config"], digest=cdg, size=len(cb))
mb = json.dumps(man, indent=3).encode(); mdg = "sha256:" + hashlib.sha256(mb).hexdigest()
requests.put(f"{REG}/v2/{REPO}/manifests/{new_tag}", data=mb, headers=H({"Content-Type": mt}), timeout=120).raise_for_status()
log("compressed total", round(sum(l["size"] for l in man["layers"]) / 1e9, 2), "GB (limit 50)")
print("PUSHED", f"docker.io/{REPO}@{mdg}")
