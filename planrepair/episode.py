"""Episode schema: one repair case = one line in episodes.jsonl.

See docs/tool_interface.md for the field-by-field contract.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Episode:
    episode_id: str
    base_task_id: str
    date: str                       # observation week, "YYYY-MM-DD"
    seed: int
    update_type: str                # price | cash | unavailable | partial_exec | composite name
    universe: list[str]             # the 10 tickers R3 may trade
    plan_tickers: list[str]         # the original plan's 5 tickers (R1/R2 stay inside these)
    prices: dict[str, float]        # UPDATED prices (dollars, cent precision) for every held/universe ticker
    cash: float                     # current cash, after the update and after any executed fills
    holdings: dict[str, int]        # current shares, already including executed fills
    orders: dict[str, int]          # ORIGINAL full plan: signed shares (+buy / -sell), executed part included
    executed: dict[str, int] = field(default_factory=dict)  # already-filled part of `orders` (same sign)
    unavailable: list[str] = field(default_factory=list)    # tickers that cannot be traded this week
    split: str | None = None        # train | validation | test | pilot | generalization
    meta: dict = field(default_factory=dict)                # anything else (kept, ignored by tools)

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in known}
        extra = {k: v for k, v in d.items() if k not in known}
        ep = cls(**kwargs)
        if extra:
            ep.meta = {**extra, **ep.meta}
        ep.holdings = {t: int(q) for t, q in ep.holdings.items()}
        ep.executed = {t: int(q) for t, q in ep.executed.items()}
        return ep

    def to_dict(self) -> dict:
        return asdict(self)

    def remaining_original(self) -> dict[str, int]:
        """Original plan minus what has already been executed."""
        tickers = set(self.orders) | set(self.executed)
        out = {}
        for t in tickers:
            r = int(self.orders.get(t, 0)) - int(self.executed.get(t, 0))
            if r:
                out[t] = r
        return out

    def is_tradable(self, ticker: str) -> bool:
        return ticker in self.universe and ticker not in self.unavailable


def load_episodes(path: str | Path) -> list[Episode]:
    return list(iter_episodes(path))


def iter_episodes(path: str | Path) -> Iterator[Episode]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Episode.from_dict(json.loads(line))


def save_episodes(episodes: Iterable[Episode], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")
