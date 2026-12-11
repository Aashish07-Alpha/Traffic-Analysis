"""Adaptive four-lane signal controller with ambulance pre-emption.

The controller is driven by video time so the dashboard can replay the exact
decisions next to the processed video.
"""

MIN_GREEN = 8.0          # seconds, lane with almost no traffic
MAX_GREEN = 40.0         # seconds, cap for a normal green phase
SECONDS_PER_UNIT = 1.5   # extra green per vehicle waiting
YELLOW_TIME = 2.0
AMBULANCE_MIN_GREEN = 12.0
AMBULANCE_MAX_GREEN = 45.0
AMBULANCE_HOLD = 3.0     # keep green while an ambulance was seen this recently
STARVATION_WAIT = 90.0   # seconds; a lane waiting longer than this jumps ahead of busier lanes

def suggested_green(load):
    """Green time (s) recommended for a lane with `load` vehicles waiting."""
    return round(min(MAX_GREEN, MIN_GREEN + SECONDS_PER_UNIT * load), 1)


class SignalController:
    def __init__(self, lane_count=4):
        self.n = lane_count
        self.green = None          # lane index that currently has the right of way
        self.phase = "start"       # green | yellow
        self.phase_start = 0.0
        self.phase_end = 0.0
        self.emergency_phase = False
        self.next_lane = None
        self.last_served = [0.0] * lane_count
        self.last_ambulance = [1e9] * lane_count

    def _score(self, lane, t):
        """Priority score: the vehicle count, plus a large boost for a lane starved too long."""
        starved = lane["index"] != self.green and t - self.last_served[lane["index"]] > STARVATION_WAIT
        return lane["load"] + (1000.0 if starved else 0.0)

    def _pick(self, lanes, t, exclude=None):
        """Returns (lane_index, is_emergency)."""
        candidates = [l for l in lanes if l["index"] != exclude]
        if not candidates:
            candidates = lanes
        amb = [l for l in candidates if l["ambulance"]]
        if amb:
            # Ambulance lane served longest ago goes first, so several ambulances take turns.
            amb.sort(key=lambda l: (self.last_served[l["index"]], self.last_ambulance[l["index"]], -l["load"]))
            return amb[0]["index"], True
        best = max(candidates, key=lambda l: self._score(l, t))
        return best["index"], False

    def _start_green(self, lanes, idx, emergency, t):
        self.green = idx
        self.phase = "green"
        self.phase_start = t
        self.emergency_phase = emergency
        self.next_lane = None
        self.last_served[idx] = t
        load = lanes[idx]["load"]
        if emergency:
            duration = max(AMBULANCE_MIN_GREEN, suggested_green(load))
        else:
            duration = suggested_green(load)
        self.phase_end = t + duration

    def update(self, t, lanes):
        """lanes: list of dicts with index, load, count, ambulance (bool)."""
        # last_ambulance holds the time an ambulance was first seen in a lane's current run.
        for l in lanes:
            i = l["index"]
            if not l["ambulance"]:
                self.last_ambulance[i] = 1e9
            elif self.last_ambulance[i] == 1e9:
                self.last_ambulance[i] = t

        if self.green is None:
            idx, emergency = self._pick(lanes, t)
            self._start_green(lanes, idx, emergency, t)
            return

        if self.phase == "green":
            cur = lanes[self.green]
            amb_other = [l for l in lanes if l["ambulance"] and l["index"] != self.green]

            if self.emergency_phase:
                # Extend while the ambulance is still here, unless another ambulance lane is waiting.
                if cur["ambulance"] and not amb_other and t > self.phase_end - AMBULANCE_HOLD:
                    if t - self.phase_start < AMBULANCE_MAX_GREEN:
                        self.phase_end = t + AMBULANCE_HOLD
            elif amb_other and t - self.phase_start >= 1.0:
                # Pre-empt the running phase for an ambulance in another lane.
                self.phase_end = t
            elif cur["ambulance"] and t > self.phase_end - AMBULANCE_HOLD:
                self.emergency_phase = True
                self.phase_end = t + AMBULANCE_HOLD

            if t >= self.phase_end:
                self.phase = "yellow"
                self.phase_start = t
                self.phase_end = t + YELLOW_TIME
                self.next_lane, self._next_emergency = self._pick(lanes, t, exclude=self.green)

        elif self.phase == "yellow":
            if t >= self.phase_end:
                idx, emergency = self._pick(lanes, t, exclude=self.green)
                self._start_green(lanes, idx, emergency, t)

    def snapshot(self, t, lanes):
        """Per-lane signal state at time t, plus ranking and recommended timings."""
        # Ambulance lanes first, then the busiest lanes (a lane starved for too long jumps ahead).
        ranked = sorted(
            lanes,
            key=lambda l: (not l["ambulance"], -self._score(l, t)),
        )
        rank = {l["index"]: i + 1 for i, l in enumerate(ranked)}
        out = []
        for l in lanes:
            i = l["index"]
            if self.green == i:
                color = "green" if self.phase == "green" else "yellow"
                remaining = max(0.0, self.phase_end - t)
            else:
                color = "red"
                remaining = None
            out.append({
                "lane": i + 1,
                "count": l["count"],
                "load": round(l["load"], 1),
                "ambulance": l["ambulance"],
                "rank": rank[i],
                "suggested_green": (
                    max(AMBULANCE_MIN_GREEN, suggested_green(l["load"]))
                    if l["ambulance"] else suggested_green(l["load"])
                ),
                "signal": color,
                "remaining": None if remaining is None else round(remaining, 1),
                "total_passed": l.get("total_passed", 0),
            })
        return {
            "t": round(t, 2),
            "active_lane": None if self.green is None else self.green + 1,
            "phase": self.phase,
            "emergency": bool(self.emergency_phase and self.phase == "green")
            or any(l["ambulance"] for l in lanes),
            "next_lane": None if self.next_lane is None else self.next_lane + 1,
            "lanes": out,
        }
