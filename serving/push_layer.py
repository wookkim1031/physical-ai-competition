#!/usr/bin/env python3
"""Push johankim1031/molmobot-droid:<new_tag> = <base_tag> + one layer that puts a checkpoint dir at /opt/molmobot/ckpt,
straight to Docker Hub through the registry API, without the Docker image store (our workstation's / disk is nearly full).
Only the new layer is uploaded; the base layers are already in the repo. The layer tar.gz is written to <workdir> (on /home).
Credentials: our workstation's ~/.docker/config.json login (read, never printed).
Usage: python3 push_layer.py <base_tag> <new_tag> <ckpt_dir> <workdir>"""
import gzip, hashlib, json, os, sys, tarfile, time
import requests

REPO = "johankim1031/molmobot-droid"; REG = "https://registry-1.docker.io"
MT_V2 = "application/vnd.docker.distribution.manifest.v2+json"; MT_OCI = "application/vnd.oci.image.manifest.v1+json"
base_tag, new_tag, ckpt, work = sys.argv[1:5]
BASIC = json.load(open(os.path.expanduser("~/.docker/config.json")))["auths"]["https://index.docker.io/v1/"]["auth"]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

def H(extra=None):
    r = requests.get("https://auth.docker.io/token", params={"service": "registry.docker.io", "scope": f"repository:{REPO}:pull,push"},
                     headers={"Authorization": "Basic " + BASIC}, timeout=60)
    r.raise_for_status(); h = {"Authorization": "Bearer " + r.json()["token"]}; h.update(extra or {}); return h

def url(loc): return loc if loc.startswith("http") else REG + loc

def upload(dg, data=None, path=None, chunk=256 << 20):
    if requests.head(f"{REG}/v2/{REPO}/blobs/{dg}", headers=H(), timeout=60).status_code == 200: log("blob already there", dg); return
    r = requests.post(f"{REG}/v2/{REPO}/blobs/uploads/", headers=H(), timeout=60); r.raise_for_status(); loc = url(r.headers["Location"])
    if data is not None:
        r = requests.put(loc, params={"digest": dg}, data=data, headers=H({"Content-Type": "application/octet-stream"}), timeout=300)
        r.raise_for_status(); return
    size = os.path.getsize(path); off = 0; tries = 0
    with open(path, "rb") as f:
        while off < size:
            f.seek(off); buf = f.read(chunk)
            try:
                r = requests.patch(loc, data=buf, timeout=900, headers=H({"Content-Type": "application/octet-stream",
                                   "Content-Range": f"{off}-{off + len(buf) - 1}", "Content-Length": str(len(buf))}))
                r.raise_for_status(); loc = url(r.headers["Location"]); off += len(buf); tries = 0
                log(f"uploaded {off / 1e9:.2f} / {size / 1e9:.2f} GB")
            except Exception as e:  # ask the registry how much it has, then go on from there
                tries += 1; log("chunk failed:", repr(e)[:200])
                if tries > 5: raise
                time.sleep(10); s = requests.get(loc, headers=H(), timeout=60)
                if s.status_code == 204 and "Range" in s.headers: off = int(s.headers["Range"].split("-")[1]) + 1; loc = url(s.headers.get("Location", loc))
    r = requests.put(loc, params={"digest": dg}, headers=H({"Content-Length": "0"}), timeout=300); r.raise_for_status()

# base manifest + config
IDX = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"
r = requests.get(f"{REG}/v2/{REPO}/manifests/{base_tag}", headers=H({"Accept": f"{MT_V2}, {MT_OCI}, {IDX}"}), timeout=60); r.raise_for_status()
man = r.json(); mt = man.get("mediaType") or r.headers["Content-Type"]
if "index" in mt or "list" in mt:  # buildx index (image + attestation): take the linux/amd64 image, push a single manifest
    sub = [m for m in man["manifests"] if m.get("platform", {}).get("os") == "linux" and m["platform"].get("architecture") == "amd64"]
    assert len(sub) == 1, man["manifests"]; log("index", r.headers.get("Docker-Content-Digest"), "-> linux/amd64", sub[0]["digest"])
    r = requests.get(f"{REG}/v2/{REPO}/manifests/{sub[0]['digest']}", headers=H({"Accept": f"{MT_V2}, {MT_OCI}"}), timeout=60); r.raise_for_status()
    man = r.json(); mt = man.get("mediaType") or r.headers["Content-Type"]
assert mt in (MT_V2, MT_OCI), mt
log("base", base_tag, mt, r.headers.get("Docker-Content-Digest"), len(man["layers"]), "layers")
r = requests.get(f"{REG}/v2/{REPO}/blobs/{man['config']['digest']}", headers=H(), timeout=60); r.raise_for_status(); conf = r.json()

# the layer: opt/, opt/molmobot/, opt/molmobot/ckpt/ (root 755) + config.yaml, model.pt (root 644)
class HashW:
    def __init__(s, f): s.f, s.h, s.n = f, hashlib.sha256(), 0
    def write(s, b): s.h.update(b); s.n += len(b); return s.f.write(b)
    def flush(s): s.f.flush()
os.makedirs(work, exist_ok=True); lay = os.path.join(work, "layer.tar.gz"); now = int(time.time())
REUSE = os.environ.get("LAYER_REUSE")  # "<digest> <diff_id> <size>" of a layer already in the repo: skip building and uploading it
class _Skip(Exception): pass
try:
  if REUSE: raise _Skip
  with open(lay, "wb") as raw:
      gzw = HashW(raw); gz = gzip.GzipFile(fileobj=gzw, mode="wb", compresslevel=1, mtime=0); tw = HashW(gz)
      with tarfile.open(fileobj=tw, mode="w|", format=tarfile.PAX_FORMAT) as tf:
          def info(name, **kw):
              ti = tarfile.TarInfo(name); ti.uid = ti.gid = 0; ti.uname = ti.gname = "root"; ti.mtime = now
              for k, v in kw.items(): setattr(ti, k, v)
              return ti
          # LAYER_FILES="src=/abs/dst,src2=/abs/dst2": a layer of these files (root 644) instead of the checkpoint dir
          files = [tuple(x.split("=", 1)) for x in os.environ.get("LAYER_FILES", "").split(",") if x] or \
                  [(os.path.join(ckpt, fn), "/opt/molmobot/ckpt/" + fn) for fn in ("config.yaml", "model.pt")]
          dirs = sorted({"/".join(dst.strip("/").split("/")[:i]) for _, dst in files for i in range(1, dst.strip("/").count("/") + 1)})
          for d in dirs: tf.addfile(info(d, type=tarfile.DIRTYPE, mode=0o755))
          for src, dst in files:
              with open(src, "rb") as f: tf.addfile(info(dst.strip("/"), size=os.path.getsize(src), mode=0o644), f)
      gz.close()
  diff_id, digest, size = "sha256:" + tw.h.hexdigest(), "sha256:" + gzw.h.hexdigest(), gzw.n
  class _T: n = tw.n
  tw = _T
except _Skip:
  digest, diff_id, size = REUSE.split(); size = int(size)
  class tw: n = 0
log(f"layer {lay}: {size / 1e9:.2f} GB gz, {tw.n / 1e9:.2f} GB tar, digest {digest}, diff_id {diff_id}")

upload(digest, path=lay); log("layer uploaded")
stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
conf["rootfs"]["diff_ids"].append(diff_id); conf["created"] = stamp
conf.setdefault("history", []).append({"created": stamp, "created_by": f"COPY {os.environ.get('LAYER_FILES') or 'ckpt ' + os.path.basename(ckpt.rstrip('/'))} (push_layer.py)"})
cb = json.dumps(conf, separators=(",", ":")).encode(); cdg = "sha256:" + hashlib.sha256(cb).hexdigest()
upload(cdg, data=cb); log("config uploaded", cdg)
lmt = "application/vnd.oci.image.layer.v1.tar+gzip" if mt == MT_OCI else "application/vnd.docker.image.rootfs.diff.tar.gzip"
man["config"] = dict(man["config"], digest=cdg, size=len(cb)); man["layers"].append({"mediaType": lmt, "size": size, "digest": digest})
mb = json.dumps(man, indent=3).encode(); mdg = "sha256:" + hashlib.sha256(mb).hexdigest()
r = requests.put(f"{REG}/v2/{REPO}/manifests/{new_tag}", data=mb, headers=H({"Content-Type": mt}), timeout=120); r.raise_for_status()
log("manifest pushed", new_tag, "digest", mdg, "registry says", r.headers.get("Docker-Content-Digest"))
r = requests.head(f"{REG}/v2/{REPO}/manifests/{new_tag}", headers=H({"Accept": mt}), timeout=60)
log("check", r.status_code, r.headers.get("Docker-Content-Digest"), "total compressed", sum(l["size"] for l in man["layers"]) / 1e9, "GB")
print("PUSHED", f"docker.io/{REPO}@{mdg}")
