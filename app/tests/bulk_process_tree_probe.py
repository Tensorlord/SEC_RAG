"""Spawns one child interpreter and reports its pid, then idles (kill-tree probe)."""

import subprocess
import sys
import time

seconds = float(sys.argv[1])
child = subprocess.Popen([sys.executable, "-c", "import sys,time; time.sleep(float(sys.argv[1]))", str(seconds)])
print(child.pid, flush=True)
time.sleep(seconds)
