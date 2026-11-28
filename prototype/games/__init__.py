"""Small games for LittleBrain characters (notes/29). See core.Game for the interface."""
from .core import Game, Observation  # noqa: F401
from .signal_game import SignalGame  # noqa: F401
from .danger_game import DangerGame  # noqa: F401

# Games the tools can load by name (viewer --game, experiment runners). Add yours here.
from .vision_games import ColourGame, MotionGame, PeripheralColourGame, ShapeGame  # noqa: F401,E402
from .planning_games import KeyDoorGame, SlowPoisonGame  # noqa: F401,E402
REGISTRY = {"keydoor": KeyDoorGame, "poison": SlowPoisonGame, "colour": ColourGame, "motion": MotionGame, "shape": ShapeGame, "peripheral": PeripheralColourGame, "signal": SignalGame, "danger": DangerGame}

from .regional_games import DelayedCueGame, ForageGame, TimingGame

REGISTRY.update(forage=ForageGame, delayed=DelayedCueGame, timing=TimingGame)
from .spatial_games import HomingGame  # noqa: E402
REGISTRY["homing"] = HomingGame
from .maze_games import DetourGame, RevaluationGame  # noqa: E402
REGISTRY["detour"] = DetourGame
REGISTRY["revaluation"] = RevaluationGame
from .crafting_games import CraftingGame  # noqa: E402
REGISTRY["crafting"] = CraftingGame
from .detail_games import DetailGame  # noqa: E402
REGISTRY["detail"] = DetailGame
