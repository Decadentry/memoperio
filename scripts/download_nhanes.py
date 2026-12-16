"""Download the NHANES 2009-2014 files used by memoperio into data/raw/.

Data source: National Center for Health Statistics (NCHS), Centers for Disease Control and Prevention,
National Health and Nutrition Examination Survey (https://www.cdc.gov/nchs/nhanes/). NHANES public-use
files are US government works in the public domain; please cite NCHS and follow the NCHS data-use
restrictions (no attempt to identify participants). The files are downloaded, never redistributed here.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{letter}.xpt"
CYCLES = {"F": 2009, "G": 2011, "H": 2013}
# periodontal chart + dentition (via acesperio), questionnaires and examination files
FILES = ("OHXPER", "OHXDEN", "DEMO", "SMQ", "DIQ", "GHB", "MCQ", "OHQ", "BPQ", "KIQ_U", "DPQ", "HUQ", "HIQ", "BMX")


def main(out: str = "data/raw") -> int:
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    for letter, year in CYCLES.items():
        for name in FILES:
            target = dest / f"{name}_{letter}.xpt"
            if target.exists() and target.stat().st_size > 0:
                print(f"cached  {target}")
                continue
            url = BASE.format(year=year, name=name, letter=letter)
            print(f"fetch   {url}")
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=180) as r:
                        data = r.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
    print("NHANES files ready (public domain, CDC/NCHS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
