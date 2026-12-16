#!/usr/bin/env python3
"""Download the small, pinned ASAP7 subset needed for this experiment."""
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "5d5989f675a395269150ddaa589afc99b3d52696"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tools/eda/asap7"
BASE = f"https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/{REVISION}/"
FILES = [
    "README.md", "LICENSE_BUILD_RUN_SCRIPTS",
    "flow/platforms/asap7/README.md",
    "flow/platforms/asap7/config.mk",
    "flow/platforms/asap7/verilog/stdcell/README.md",
    "flow/platforms/asap7/lef/asap7_tech_1x_201209.lef",
    "flow/platforms/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef",
]
for group, date in [("AO", "211120"), ("INVBUF", "220122"),
                    ("OA", "211120"), ("SEQ", "220123"), ("SIMPLE", "211120")]:
    suffix = "" if group == "SEQ" else ".gz"
    FILES.append(f"flow/platforms/asap7/lib/NLDM/asap7sc7p5t_{group}_RVT_TT_nldm_{date}.lib{suffix}")
    vdate = "220101" if group == "SEQ" else "201020"
    FILES.append(f"flow/platforms/asap7/verilog/stdcell/asap7sc7p5t_{group}_RVT_TT_{vdate}.v")


def download(path):
    target = DEST / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(BASE + path, timeout=120) as response:
            data = response.read()
        # ORFS retains an older SIMPLE filename as a Git symlink.
        if path.endswith(".gz") and not data.startswith(b"\x1f\x8b"):
            with urllib.request.urlopen(BASE + str(Path(path).parent / data.decode().strip()), timeout=120) as response:
                data = response.read()
        target.write_bytes(data)
    data = target.read_bytes()
    if path.endswith(".gz"):
        target.with_suffix("").write_bytes(gzip.decompress(data))
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(download, FILES))
    (DEST / "manifest.json").write_text(json.dumps({
        "repository": "The-OpenROAD-Project/OpenROAD-flow-scripts",
        "revision": REVISION, "files": records,
    }, indent=2) + "\n")
    print(f"Installed {len(records)} pinned files in {DEST}")


if __name__ == "__main__":
    main()
