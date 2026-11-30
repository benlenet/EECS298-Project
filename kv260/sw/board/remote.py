"""Small SSH helper for the KV260 (paramiko): run commands, sudo, copy files.

Login: key ~/.ssh/kria if present, else the password in the KRIA_PW environment variable.
sudo: password from KRIA_PW (sent on stdin to `sudo -S`, never written to disk or logs).
Board address and user come from env/board.yaml (access.host / access.user) unless given.

CLI:
  python sw/board/remote.py run "<command>" [--sudo] [--timeout S]
  python sw/board/remote.py put <local> <remote>          (files or directories)
  python sw/board/remote.py get <remote> <local>
  python sw/board/remote.py install-key                    (append ~/.ssh/kria.pub to authorized_keys)
"""
import argparse
import os
import posixpath
import stat
import sys
from pathlib import Path

import paramiko
import yaml

HERE = Path(__file__).resolve().parent
KEY = Path.home() / ".ssh" / "kria"
KNOWN = Path(r"C:\Users\areeb\spikgru-work\board_known_hosts")


def board_cfg():
    cfg = yaml.safe_load((HERE.parent.parent / "env" / "board.yaml").read_text())
    acc = cfg.get("access", {})
    return acc.get("host", "kria"), acc.get("user", "ubuntu")


def connect(host=None, user=None, timeout=15):
    h, u = board_cfg()
    host, user = host or h, user or u
    cli = paramiko.SSHClient()
    if KNOWN.exists():
        cli.load_host_keys(str(KNOWN))
    cli.set_missing_host_key_policy(paramiko.RejectPolicy() if KNOWN.exists() else paramiko.AutoAddPolicy())
    kw = dict(username=user, timeout=timeout, allow_agent=False, look_for_keys=False)
    try:
        if KEY.exists():
            cli.connect(host, key_filename=str(KEY), **kw)
        else:
            raise paramiko.AuthenticationException("no key")
    except paramiko.AuthenticationException:
        pw = os.environ.get("KRIA_PW")
        if not pw:
            raise SystemExit("key login failed and KRIA_PW is not set")
        cli.connect(host, password=pw, **kw)
    if not KNOWN.exists():
        cli.save_host_keys(str(KNOWN))
    return cli


def run(cli, cmd, sudo=False, timeout=600, echo=True):
    """Run a shell command; return (rc, stdout, stderr)."""
    if sudo:
        pw = os.environ.get("KRIA_PW")
        if not pw:
            raise SystemExit("sudo needs KRIA_PW")
        cmd = "sudo -S -p '' bash -c %s" % _q(cmd)
    stdin, out, err = cli.exec_command(cmd, timeout=timeout)
    if sudo:
        stdin.write(pw + "\n")
        stdin.flush()
    o = out.read().decode(errors="replace")
    e = err.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    if echo:
        sys.stdout.write(o)
        if e.strip():
            sys.stdout.write("[stderr] " + e)
        if rc:
            print("[rc=%d]" % rc)
    return rc, o, e


def _q(s):
    return "'" + s.replace("'", "'\\''") + "'"


def put(cli, local, remote):
    """Copy a file or a directory tree (remote parents are created)."""
    sftp = cli.open_sftp()
    local = Path(local)

    def mkdirs(d):
        parts, cur = d.split("/"), ""
        for p in parts:
            cur = (cur + "/" + p) if cur else (p or "/")
            if cur in ("", "/"):
                continue
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    n = 0
    if local.is_dir():
        for f in sorted(local.rglob("*")):
            if f.is_file():
                r = posixpath.join(remote, f.relative_to(local).as_posix())
                mkdirs(posixpath.dirname(r))
                sftp.put(str(f), r)
                n += 1
    else:
        mkdirs(posixpath.dirname(remote))
        sftp.put(str(local), remote)
        n = 1
    sftp.close()
    return n


def get(cli, remote, local):
    sftp = cli.open_sftp()
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    if stat.S_ISDIR(sftp.stat(remote).st_mode):
        for e in sftp.listdir_attr(remote):
            sub = posixpath.join(remote, e.filename)
            if stat.S_ISDIR(e.st_mode):
                sftp.close()
                get(cli, sub, Path(local) / e.filename)
                sftp = cli.open_sftp()
            else:
                Path(local).mkdir(parents=True, exist_ok=True)
                sftp.get(sub, str(Path(local) / e.filename))
    else:
        sftp.get(remote, str(local))
    sftp.close()


def install_key(cli):
    pub = (KEY.with_suffix(".pub")).read_text().strip()
    cmd = ("mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && "
           "chmod 600 ~/.ssh/authorized_keys && (grep -qxF %s ~/.ssh/authorized_keys || echo %s >> ~/.ssh/authorized_keys)"
           % (_q(pub), _q(pub)))
    return run(cli, cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["run", "put", "get", "install-key"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--sudo", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    cli = connect()
    try:
        if a.op == "run":
            rc, _, _ = run(cli, " ".join(a.args), sudo=a.sudo, timeout=a.timeout)
            return rc
        if a.op == "put":
            print("copied %d file(s)" % put(cli, a.args[0], a.args[1]))
        elif a.op == "get":
            get(cli, a.args[0], a.args[1])
        elif a.op == "install-key":
            return install_key(cli)[0]
    finally:
        cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
