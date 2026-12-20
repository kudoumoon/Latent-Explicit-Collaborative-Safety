"""V3 capacity model. Binary units, one process per task, unchanged native kernels."""
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite

MIB = 2**20
GIB = 2**30
# (allocated, reserved, NVML own) byte peaks. References in GPU_SCHEDULER_V3.md.
STREAM = (13101716480, 13822328832, 14256439296)
ROUNDTRIP = (15973616128, 18759024640, 19176357888)
PREFIX = (16043155968, 20870856704, 21288189952)
ENDPOINTS = (48, 52, 48, 44, 62, 52)
CLIPS = (124, 134)


def blocks(value):
    return ceil(value/(64*MIB))*(64*MIB)


@dataclass(frozen=True)
class Plan:
    family: str
    rank: int
    units: int
    seconds: float
    observed: tuple
    workspace: int
    source: str
    reserve_floor: int = 0
    overhead_floor: int = 0

    def __post_init__(self):
        allocated, reserved, sampled = self.observed
        if not (0 < allocated <= reserved and sampled > 0 and self.workspace >= 0
                and self.reserve_floor >= 0 and self.overhead_floor >= 0
                and 0 <= self.rank <= 3 and self.units > 0 and self.seconds > 0
                and isfinite(self.seconds) and self.source):
            raise ValueError("invalid or unmeasured workload")

    @property
    def reserve_basis(self):
        return max(self.reserve_floor, self.observed[1]+self.workspace)

    @property
    def device_overhead(self):
        return max(self.overhead_floor, self.observed[2]-self.observed[1])

    @property
    def allocator(self):
        # Historical PyTorch peaks include all frozen native layers, not just weights.
        return blocks(self.reserve_basis*1.10)

    @property
    def cap(self):
        # Kernel/module overhead outside the allocator. A planning estimate.
        return max(self.allocator+blocks(self.device_overhead+256*MIB), self.observed[2])

    @property
    def need(self):
        return self.cap+blocks(max(GIB, .06*self.cap))

    def record(self):
        return dict(**asdict(self), reserve_basis=self.reserve_basis,
                    device_overhead=self.device_overhead, allocator=self.allocator,
                    cap=self.cap, need=self.need)

    def measured(self, seal, peak, seconds, run):
        """Only use a completed, checksum-verified shard of the identical workload."""
        values = (seal["allocated"], seal["reserved"], peak)
        if not 0 < values[0] <= values[1] or peak <= 0 or not seconds > 0:
            raise ValueError("missing measurement")
        # Keep the exact source peaks separate from cross-run capacity estimates.
        return replace(self, observed=values, reserve_floor=self.reserve_basis,
                       overhead_floor=self.device_overhead, workspace=0,
                       seconds=seconds, source=run)


def profile(family, index=0):
    if family == "write_probe" and index == 0:
        # E4.38 generation 1, plus one more 54-block visual bank at peak
        # (A+joint), 8-frame activations, temporary two-branch checks and L2.
        extra = blocks(54*2*2*16*6240*128*2+2304*MIB)
        return Plan(family, 1, 4, 320., (13586714624, 14250147840, 14684258304),
                    extra, "E4.38 part 1 + 4 extra cached positions and joint checks")
    if family == "display_probe" and index == 0:
        # 16 extra decoded images, input frames, FP16/FP32 conversion buffers.
        return Plan(family, 1, 2, 80., tuple(map(max, zip(PREFIX, ROUNDTRIP))),
                    768*MIB, "E4.30+34 + 16 extra frames and conversion")
    if family == "gen" and 0 <= index < len(ENDPOINTS):
        n = ENDPOINTS[index]
        # B27: 2 camera branches, 16 heads, 6240 tokens, width 128.
        # Extra BF16 Q/K/O, FP32 K/V, FP64 reference K or V and row workspaces.
        extra = blocks(2*16*6240*128*(2*5+4*3+8*2)+256*MIB)
        return Plan(family, 0, n, 120+n*4*2.475, STREAM, extra, "E4.27 streamed BF16")
    if family == "video" and 0 <= index < len(CLIPS):
        n = CLIPS[index]
        return Plan(family, 0, n, 1154.88*n/192, PREFIX, 0, "E4.34 native 29 frames")
    if family == "codec" and index == 0:
        return Plan(family, 1, 48, 2000.65-144*5.4,
                    tuple(map(max, zip(PREFIX, ROUNDTRIP))), 64*MIB,
                    "E4.30+34 native encode/decode with two live codes")
    if family == "roundtrip" and index == 0:
        return Plan(family, 1, 288, 2000.65, ROUNDTRIP, 0, "E4.30 native")
    if family == "prefix" and index == 0:
        return Plan(family, 1, 192, 1154.88, PREFIX, 0, "E4.34 native")
    raise ValueError("unprofiled job requires a reviewed native engineering measurement")


def efficiency(state, plan, variation):
    """Ranking heuristic in seconds, never a time/SM admission veto."""
    headroom = state.free-plan.need-variation
    pressure = GIB/(GIB+max(0, headroom))
    return plan.seconds*(1+.008*state.sm+.002*state.engine+.15*pressure+variation/plan.need)
