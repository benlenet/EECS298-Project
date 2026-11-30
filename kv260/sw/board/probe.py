"""Read-only board check: logs in to the KV260 and prints OS, tools and account facts. Changes nothing.
usage: KRIA_PW=... python sw/board/probe.py <host> <user>   (password from the environment, never stored)
Host key is recorded in C:/Users/areeb/spikgru-work/board_known_hosts on first contact."""
import os
import sys

import paramiko

HOST, USER = sys.argv[1], sys.argv[2]
KH = r"C:\Users\areeb\spikgru-work\board_known_hosts"

cli = paramiko.SSHClient()
if os.path.exists(KH):
    cli.load_host_keys(KH)
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    cli.connect(HOST, username=USER, password=os.environ["KRIA_PW"], timeout=10, allow_agent=False, look_for_keys=False)
except paramiko.AuthenticationException as e:
    print("LOGIN FAILED:", e)
    sys.exit(3)
cli.save_host_keys(KH)
k = cli.get_transport().get_remote_server_key()
print("login OK; host key %s SHA256:%s" % (k.get_name(), k.fingerprint.split(":", 1)[-1] if hasattr(k, "fingerprint") else "?"))

CMDS = [
    "whoami; hostname; uptime -p",
    "grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release",
    "uname -srm",
    "nproc; free -m | sed -n 2p",
    "df -h / | tail -1",
    "cat /proc/device-tree/model 2>/dev/null | tr -d '\\0'; echo",
    "cat /sys/firmware/devicetree/base/chosen/overlay/model 2>/dev/null | tr -d '\\0'; echo",
    "for t in gcc g++ make python3 git xmutil fpgautil dfx-mgr-client; do printf '%s: ' $t; command -v $t || echo missing; done",
    "gcc --version 2>/dev/null | head -1; python3 --version",
    "ls -d /usr/local/share/pynq-venv /home/root/jupyter_notebooks 2>/dev/null || echo 'no pynq-venv found'",
    "id -nG",
    "chage -l $(whoami) 2>&1 | head -3",
]
for c in CMDS:
    _, out, err = cli.exec_command(c, timeout=20)
    o, e = out.read().decode(errors="replace").strip(), err.read().decode(errors="replace").strip()
    print("$ " + c)
    if o:
        print(o)
    if e:
        print("[stderr] " + e)
cli.close()
