"""verifiers (v1) environment for AtheneiOT-Gym.

    vf-validate atheneiot-traj-env -n 20 --runtime.type subprocess
"""
from .taskset import TrajTaskset

__all__ = ["TrajTaskset"]
