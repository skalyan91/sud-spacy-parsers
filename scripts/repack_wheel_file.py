#!/usr/bin/env python
"""Replace one bundled file inside a built wheel, updating RECORD, and nothing else.

    repack_wheel_file.py WHEEL PATH_IN_WHEEL SRC_FILE

Written for lzh 0.3.6: `package_sud.sh` copies `scripts/clause_parser.py` from the WORKING TREE, which held an unrelated
uncommitted edit (the arc-factored `parse_conf` carry), so a code-only-identical release came out with different code.
`git show HEAD:scripts/clause_parser.py > /tmp/cp.py` and this script put the committed file back. The same recipe the
0.2.0 SEG_BATCH re-clobbers used (unpack, edit the bundled file, repack): RECORD and that file are the only entries that
change.
"""
import base64
import hashlib
import sys
import zipfile


def digest(b):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()


def main():
    wheel, inner, src = sys.argv[1:4]
    new = open(src, "rb").read()
    zin = zipfile.ZipFile(wheel)
    names = zin.namelist()
    if inner not in names:
        raise SystemExit(f"{inner} not in {wheel}")
    rec = next(n for n in names if n.endswith(".dist-info/RECORD"))
    tmp = wheel + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == inner:
                data = new
            elif info.filename == rec:
                lines = [f"{inner},{digest(new)},{len(new)}" if l.startswith(inner + ",") else l
                         for l in data.decode().splitlines()]
                data = ("\n".join(lines) + "\n").encode()
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = info.external_attr
            out.writestr(zi, data)
    zin.close()
    import os
    os.replace(tmp, wheel)
    print(f"{wheel}: {inner} replaced by {src} ({len(new)} bytes); RECORD updated")


if __name__ == "__main__":
    main()
