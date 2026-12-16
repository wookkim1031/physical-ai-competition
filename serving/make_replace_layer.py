#!/usr/bin/env python3
"""Make push/replace_layer.py from push/push_layer.py: same layer build and upload, but the new layer REPLACES layer
REPLACE_INDEX (manifest layer, rootfs diff_id and the matching non-empty history entry) instead of being appended.
Used to swap the MolmoBot checkpoint layer without growing the unpacked image (55 GB board limit)."""
import sys
src = open(sys.argv[1]).read()
subs = [
    ('conf["rootfs"]["diff_ids"].append(diff_id)',
     'IDX = int(os.environ["REPLACE_INDEX"]); assert len(man["layers"]) == len(conf["rootfs"]["diff_ids"]); '
     'log("replacing layer", IDX, man["layers"][IDX]["digest"], conf["rootfs"]["diff_ids"][IDX]); '
     'conf["rootfs"]["diff_ids"][IDX] = diff_id'),
    ('conf.setdefault("history", []).append(',
     '_ne = [i for i, h in enumerate(conf["history"]) if not h.get("empty_layer")]; assert len(_ne) == len(man["layers"]); '
     'conf["history"].__setitem__(_ne[IDX], '),
    ('man["layers"].append({"mediaType": lmt, "size": size, "digest": digest})',
     'man["layers"][IDX] = {"mediaType": lmt, "size": size, "digest": digest}'),
]
for a, b in subs:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
