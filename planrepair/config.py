"""Shared constants for the repair task.

All money is handled in integer cents. Percentages are kept as integers so
that the validator and the CP-SAT model use exactly the same arithmetic.
"""

# Fee: 0.1% of each order's notional, rounded UP to the cent.
FEE_NUM = 1
FEE_DEN = 1000

# A single stock may be at most 35% of the fixed pre-repair portfolio value.
MAX_WEIGHT_PCT = 35

# Stock holdings must be at least 90% of the fixed pre-repair portfolio value.
MIN_INVESTED_PCT = 90

# Tools are tried in this order when labelling (first success wins).
TOOL_ORDER = ("R1", "R2", "R3")

# Per-tool wall-clock limit in seconds (tentative; fix after the pilot).
DEFAULT_TIME_LIMIT = 1.0

LABEL_NO_ACTION = "no_action"
LABEL_NO_SUCCESS = "no_success"
