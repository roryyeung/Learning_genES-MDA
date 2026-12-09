"""Fake forward model: reads in.txt, writes out.txt = 2*x + member number.

The member number comes from the working directory's name (member_0007 -> 7).
Exits with status 1 for members listed in FAIL_MEMBERS (env var, e.g. "3,7").
Exits 0 without writing out.txt for members listed in SKIP_WRITE_MEMBERS.
"""
import os, sys, time
from pathlib import Path
member = int(Path.cwd().name.split("_")[-1])
if str(member) in os.environ.get("FAIL_MEMBERS", "").split(","):
    sys.exit("fake failure for member %d" % member)
if str(member) in os.environ.get("SKIP_WRITE_MEMBERS", "").split(","):
    sys.exit(0)
x = [float(v) for v in open("in.txt").read().split()]
time.sleep(0.05)
open("out.txt", "w").write(" ".join(str(2 * v + member) for v in x))
