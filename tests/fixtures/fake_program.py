"""Fake forward model: reads in.txt, writes out.txt = 2*x + member number.

The member number comes from the working directory's name (member_0007 -> 7).
Exits with status 1 for members listed in the FAIL_MEMBERS environment variable.
"""
import os, sys, time
from pathlib import Path
member = int(Path.cwd().name.split("_")[-1])
if str(member) in os.environ.get("FAIL_MEMBERS", "").split(","):
    sys.exit("fake failure for member %d" % member)
x = [float(v) for v in open("in.txt").read().split()]
time.sleep(0.05)
open("out.txt", "w").write(" ".join(str(2 * v + member) for v in x))
