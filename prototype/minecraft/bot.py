"""The Python side of the brain-Minecraft bridge (note 127): runs bridge.js (one Mineflayer bot) and talks JSON lines."""
import base64
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Bot:
    def __init__(self, name="brain0", port=25570, timeout=60):
        self.proc = subprocess.Popen(["node", str(HERE / "bridge.js"), name, str(port)], cwd=HERE, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1)
        msg = self._read()
        if not msg.get("ready"):
            raise RuntimeError(f"the bot did not join: {msg}")

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("bridge closed: " + self.proc.stderr.read()[-500:])
        return json.loads(line)

    def call(self, cmd, **kw):
        self.proc.stdin.write(json.dumps(dict(cmd=cmd, **kw)) + "\n")
        self.proc.stdin.flush()
        out = self._read()
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def grid(self, r=16, down=4, up=12):
        g = self.call("grid", r=r, down=down, up=up)
        nx, ny, nz = g["dims"]
        data = np.frombuffer(base64.b64decode(g["data"]), np.uint16).reshape(ny, nz, nx)
        return dict(origin=np.array(g["origin"]), blocks=data, palette=g["palette"])

    def state(self):
        return self.call("state")

    def act(self, ms=250, turn=0.0, pitch=0.0, **controls):
        return self.call("act", controls=controls, turn=turn, pitch=pitch, ms=ms)

    def dig(self, pos=None, tool=None):
        kw = {"pos": [int(v) for v in pos]} if pos is not None else {}
        if tool:
            kw["tool"] = tool
        return self.call("dig", **kw)

    def craft(self, item):
        return self.call("craft", item=item)

    def place_table(self, pos=None, item=None):
        kw = {"pos": [int(v) for v in pos]} if pos is not None else {}
        if item:
            kw["item"] = item
        return self.call("place_table", **kw)

    def smelt_start(self):
        return self.call("smelt_start")

    def smelt_take(self):
        return self.call("smelt_take")

    def attack(self):
        return self.call("attack")

    def eat(self):
        return self.call("eat")

    def looking_at(self):
        return self.call("looking_at")

    def close(self):
        try:
            self.call("quit")
        except Exception:
            pass
        self.proc.wait(10)
