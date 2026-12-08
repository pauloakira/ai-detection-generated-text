"""Spend guard for the Modal benchmark run (pure functions, unit-tested without Modal).

Cost model (modal.com/pricing, read 2026-12-07; per second):
    GPU  L4 $0.000206, A10 $0.000275, T4 $0.000150, L40S $0.000553
    CPU  $0.0000131 per physical core, memory $0.00000222 per GiB (billed on GPU containers too)

Hard ceiling (what Modal itself enforces, whatever the throughput turns out to be):
    prepare   PREP_TIMEOUT_S x CPU-container rate
    scoring   n_shards x shard_timeout x GPU-container rate      (timeout is per shard call)
            + n_containers x STARTUP_TIMEOUT_S x GPU-container rate  (model load, @modal.enter)
The launcher refuses to start unless this ceiling is <= --max-usd, and refuses the full run
unless the projection from the timing test x SAFETY is <= --max-usd as well. While running it
also adds up the measured seconds of finished shards and stops submitting once the measured
spend plus the ceiling of the shards still running would exceed --max-usd.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

GPU_PRICE = {"L4": 0.000206, "A10": 0.000275, "T4": 0.000150, "L40S": 0.000553}
CPU_PRICE = 0.0000131
MEM_PRICE = 0.00000222

PREP_CPU, PREP_MEM_GIB, PREP_TIMEOUT_S = 4, 16, 45 * 60
GPU_CPU, GPU_MEM_GIB = 4, 16
STARTUP_TIMEOUT_S = 600
MAX_SHARD_S = 3 * 3600
SAFETY = 1.25          # projection margin for the full run
TIMEOUT_FACTOR = 2.0   # shard timeout >= this x the shard's projected seconds (+ fixed slack)
SHARD_SLACK_S = 120


class BudgetError(RuntimeError):
    pass


def gpu_rate(gpu: str) -> float:
    return GPU_PRICE[gpu] + GPU_CPU * CPU_PRICE + GPU_MEM_GIB * MEM_PRICE


def prep_cap_usd() -> float:
    return PREP_TIMEOUT_S * (PREP_CPU * CPU_PRICE + PREP_MEM_GIB * MEM_PRICE)


def n_windows(n_words: int) -> int:
    """Windows the app cuts from a text of n_words (pipeline.textnorm.windows)."""
    if n_words <= 0:
        return 0
    if n_words <= 400:
        return 1
    return math.ceil((n_words - 400) / 350) + 1


@dataclass
class Shard:
    bench: str
    index: int
    start: int          # range of unique texts [start, stop)
    stop: int
    windows: int
    projected_s: float = 0.0


@dataclass
class Plan:
    gpu: str
    gpus: int
    shards: list[Shard]
    shard_timeout_s: int
    projected_usd: float
    ceiling_usd: float
    rate_per_s: float
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{len(self.shards)} shards on up to {self.gpus} x {self.gpu}: projected "
                f"${self.projected_usd:.2f}, hard ceiling ${self.ceiling_usd:.2f} "
                f"(shard timeout {self.shard_timeout_s}s)")


def make_shards(win_per_text: dict[str, list[int]], shard_windows: int) -> list[Shard]:
    """Cut each bench's unique texts (in order) into shards of about shard_windows windows."""
    shards = []
    for bench, wins in win_per_text.items():
        i, k = 0, 0
        while i < len(wins):
            j, acc = i, 0
            while j < len(wins) and (acc == 0 or acc + wins[j] <= shard_windows):
                acc += wins[j]
                j += 1
            shards.append(Shard(bench, k, i, j, acc))
            i, k = j, k + 1
    return shards


def plan_timing(gpu: str, max_usd: float, timeout_s: int = 1200) -> Plan:
    """Timing test: one container, one call. Refuse if its hard ceiling exceeds max_usd."""
    _check_max(max_usd)
    r = gpu_rate(gpu)
    ceiling = prep_cap_usd() + (timeout_s + STARTUP_TIMEOUT_S) * r
    if ceiling > max_usd:
        raise BudgetError(f"timing test ceiling ${ceiling:.2f} (prepare ${prep_cap_usd():.2f} + "
                          f"{timeout_s}s + {STARTUP_TIMEOUT_S}s startup on {gpu}) > --max-usd "
                          f"{max_usd}")
    return Plan(gpu, 1, [], timeout_s, projected_usd=float("nan"), ceiling_usd=ceiling,
                rate_per_s=r)


def plan_full(win_per_text: dict[str, list[int]], timing: dict, gpu: str, gpus: int,
              max_usd: float, prep_spent_usd: float, shard_windows: int = 20000) -> Plan:
    """timing: {"gpu", "windows_per_s", "load_s"} measured by the timing test on the same GPU."""
    _check_max(max_usd)
    if timing.get("gpu") != gpu:
        raise BudgetError(f"timing test was on {timing.get('gpu')}, not {gpu}: run it on {gpu}")
    wps = float(timing["windows_per_s"])
    if not wps > 0:
        raise BudgetError("timing has no throughput")
    r = gpu_rate(gpu)
    shards = make_shards(win_per_text, shard_windows)
    if not shards:
        raise BudgetError("nothing to score")
    for s in shards:
        s.projected_s = s.windows / wps
    gpus = max(1, min(gpus, len(shards)))
    load = float(timing.get("load_s", 120))
    projected = prep_spent_usd + (sum(s.projected_s for s in shards) + gpus * load) * r
    need = max(s.projected_s for s in shards) * TIMEOUT_FACTOR + SHARD_SLACK_S
    minimum = max(projected * SAFETY,
                  prep_spent_usd + (len(shards) * need + gpus * STARTUP_TIMEOUT_S) * r)
    if projected * SAFETY > max_usd:
        raise BudgetError(f"projected ${projected:.2f} x safety {SAFETY} = "
                          f"${projected * SAFETY:.2f} > --max-usd {max_usd}; nothing started "
                          f"(smallest --max-usd that passes: {math.ceil(minimum * 100) / 100})")
    room = (max_usd - prep_spent_usd - gpus * STARTUP_TIMEOUT_S * r) / (len(shards) * r)
    timeout = int(min(MAX_SHARD_S, room))
    if timeout < need:
        raise BudgetError(f"--max-usd {max_usd} leaves a shard timeout of {timeout}s, below the "
                          f"{need:.0f}s a shard may need ({TIMEOUT_FACTOR}x projection + "
                          f"{SHARD_SLACK_S}s); smallest --max-usd that passes: "
                          f"{math.ceil(minimum * 100) / 100}")
    ceiling = prep_spent_usd + (len(shards) * timeout + gpus * STARTUP_TIMEOUT_S) * r
    assert ceiling <= max_usd + 1e-9
    return Plan(gpu, gpus, shards, timeout, projected, ceiling, r)


class RunningSpend:
    """Measured spend while shards finish; tells the launcher when to stop submitting."""

    def __init__(self, plan: Plan, max_usd: float, already_usd: float):
        self.plan, self.max_usd, self.spent = plan, max_usd, already_usd

    def add(self, seconds: float) -> None:
        self.spent += seconds * self.plan.rate_per_s

    def may_continue(self, running: int) -> bool:
        worst_running = running * (self.plan.shard_timeout_s + STARTUP_TIMEOUT_S) * self.plan.rate_per_s
        return self.spent + worst_running <= self.max_usd


def _check_max(max_usd: float) -> None:
    if not (max_usd and max_usd > 0):
        raise BudgetError("--max-usd is required and must be > 0")
