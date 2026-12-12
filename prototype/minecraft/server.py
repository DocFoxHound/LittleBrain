"""Start, command and stop the local training server (Minecraft Java 26.1; note 126).

The server runs as a child process; commands go to its console (stdin), so nothing needs network access beyond
127.0.0.1. Lockstep time (/tick freeze, /tick step) is sent the same way.
"""
import os
import subprocess
import threading
import time
from pathlib import Path

SERVER_DIR = Path(os.environ.get("MC_SERVER_DIR", Path.home() / "minecraft-training-server"))
JAVA = os.environ.get("MC_JAVA", "/usr/lib/jvm/java-25-openjdk/bin/java")


class Server:
    def __init__(self, memory="3G"):
        self.proc = subprocess.Popen([JAVA, f"-Xmx{memory}", "-Xms1G", "-jar", "server.jar", "nogui"],
                                     cwd=SERVER_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.lines, self.ready = [], threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        if not self.ready.wait(120):
            raise RuntimeError("the server did not start: " + "".join(self.lines[-5:]))

    def _read(self):
        for line in self.proc.stdout:
            self.lines.append(line)
            if "Done (" in line:
                self.ready.set()

    def command(self, cmd, wait=0.2):
        """Send a console command; return the log lines it produced."""
        n = len(self.lines)
        self.proc.stdin.write(cmd.lstrip("/") + "\n")
        self.proc.stdin.flush()
        time.sleep(wait)
        return self.lines[n:]

    def sync(self, timeout=2.0):
        """Wait until the server has handled every command sent so far (note 139): it handles them in order, so
        a marker's echo in the log means the rest are done; instead of a fixed sleep after each command."""
        self._mark = getattr(self, "_mark", 0) + 1
        tag = f"sync-{self._mark}"
        n = len(self.lines)
        self.proc.stdin.write(f"say {tag}\n")
        self.proc.stdin.flush()
        end = time.time() + timeout
        while time.time() < end:
            if any(tag in line for line in self.lines[n:]):
                return True
            time.sleep(0.005)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.command("stop", wait=0)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
