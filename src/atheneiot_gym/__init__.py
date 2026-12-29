"""atheneiot-gym: an agentic trajectory-inference environment for cell populations.

Procedural time courses with a hidden day and known ground truth, tools that
expose snapshots and cross-validation of optimal-transport interpolation methods
(built on atheneiot), a verifiable reward, baselines, an OpenAI-compatible agent
loop, and trace inspection with failure attribution.
"""
from .env import SYSTEM_PROMPT, TOOLS, Episode
from .scoring import score
from .sim import REGIMES, make_course

__version__ = "0.1.0"
__all__ = ["Episode", "REGIMES", "SYSTEM_PROMPT", "TOOLS", "make_course", "score"]
