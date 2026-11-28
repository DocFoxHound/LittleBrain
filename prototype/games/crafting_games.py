"""
Crafting (plan phase 4, note 100): goals, sub-goals and routines, like Minecraft's recipes.

CraftingGame: the character's inventory is shown as a picture (a slot each for log, planks and sticks, filled when it
has one). Actions: chop (gives a log), make planks (needs a log), make sticks (needs planks), make a pickaxe (needs
sticks), make a sword (needs sticks), and wait. A recipe whose ingredient is missing does nothing. Each episode's
goal, a pickaxe or a sword, is shown only at the first step (an icon at the top, and obs.body["want"] = [pickaxe,
sword]); after that the picture looks the same for both goals, so the goal has to be held in mind. Making the goal
pays +1; making the other tool ends the episode with nothing; each step -0.02; at most 10 steps. The chain is 4 steps
(chop, planks, sticks, tool). info["outcome"] = [made a pickaxe, made a sword] this step.
"""
import numpy as np

from .core import Game, Observation

SIZE = 32
ITEMS = ("log", "planks", "sticks")
# Big, clearly coloured panels: small brown icons on grey looked alike to the visual system (note 100)
SLOT = {"log": (1 / 6, (0.9, 0.15, 0.1)), "planks": (0.5, (0.15, 0.85, 0.2)), "sticks": (5 / 6, (0.15, 0.25, 0.95))}
GOAL_ICON = {0: (0.95, 0.95, 0.95), 1: (0.05, 0.05, 0.05)}   # pickaxe white, sword black


class CraftingGame(Game):
    n_actions = 6
    action_names = ("chop", "planks", "sticks", "pickaxe", "sword", "wait")

    def __init__(self, seed=0, limit=10):
        self.rng = np.random.default_rng(seed)
        self.limit = limit
        self.episode = -1

    def _picture(self, show_goal):
        img = np.full((SIZE, SIZE, 3), 0.5, np.float32)
        yy, xx = (np.mgrid[0:SIZE, 0:SIZE] + 0.5) / SIZE
        for item in ITEMS:
            if self.inv[item]:
                x, colour = SLOT[item]
                img[(np.abs(xx - x) < 1 / 6) & (yy > 0.45)] = colour
        if show_goal:
            img[(np.abs(xx - 0.5) < 0.3) & (yy < 0.4)] = GOAL_ICON[self.goal]
        return img

    def reset(self):
        self.episode += 1
        self.goal = int(self.rng.integers(2))
        self.inv = {k: False for k in ITEMS}
        self.t, self.chain = 0, []
        want = [1.0, 0.0] if self.goal == 0 else [0.0, 1.0]
        return Observation(self._picture(True), body={"want": want, "holding": self.holding()})

    def holding(self):
        """What the character carries, as a body sense (touch / proprioception), besides the picture (note 101)."""
        return [float(self.inv[k]) for k in ITEMS]

    def step(self, action):
        a = self.action_names[int(action)]
        made = None
        if a == "chop":
            self.inv["log"] = True
        elif a == "planks" and self.inv["log"]:
            self.inv["planks"] = True
        elif a == "sticks" and self.inv["planks"]:
            self.inv["sticks"] = True
        elif a in ("pickaxe", "sword") and self.inv["sticks"]:
            made = 0 if a == "pickaxe" else 1
        self.t += 1
        self.chain.append(a)
        outcome = [0.0, 0.0]
        if made is not None:
            outcome[made] = 1.0
        success = made == self.goal
        reward = (1.0 if success else 0.0) - 0.02
        timeout = made is None and self.t >= self.limit
        done = made is not None or timeout
        info = {"episode": self.episode, "goal": self.goal, "outcome": outcome, "done": done, "timeout": timeout,
                "success": success if done else None, "wrong_tool": made is not None and not success,
                "steps": self.t if done else None}
        return Observation(self._picture(False), body={"holding": self.holding()}), reward, done, info
