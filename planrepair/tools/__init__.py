"""Repair tools. Every tool has the signature

    repair(ep: Episode, time_limit: float) -> RepairOutput

and returns the FULL new order dict (executed part included), or None.
Whether the result is a valid repair is decided only by planrepair.validator.
"""
from ._common import RepairOutput
from .r1_scale import repair as r1
from .r2_greedy import repair as r2
from .r3_cpsat import repair as r3

TOOLS = {"R1": r1, "R2": r2, "R3": r3}

__all__ = ["TOOLS", "RepairOutput", "r1", "r2", "r3"]
