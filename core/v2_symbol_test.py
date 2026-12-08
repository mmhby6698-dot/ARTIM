"""Symbol-grounding test protocol for ARTIM v2 (a scripted *human*, not behaviour).

Every ``period`` ticks the human sends either the rewarded symbol or the decoy
(alternating). For the rewarded symbol, food appears ``delay`` ticks later at
the spot where the organism was when the symbol was sent. For the decoy
nothing happens. The presence point is hidden from the organism
(``v2_presence_visible: False``), so the symbol is the only cue.

A trial "reaches" when the organism is within ``radius`` (Manhattan) of the
spot at the moment the delay ends — measured the same way for both symbols.
Swapping the two symbols (``rewarded=5, decoy=3``) is the control.
"""

from typing import Any, Dict, List, Optional


class SymbolGroundingTest:
    def __init__(self, world, rewarded: int = 3, decoy: int = 5, period: int = 250, delay: int = 8,
                 radius: int = 1) -> None:
        self.world = world
        self.rewarded, self.decoy = int(rewarded), int(decoy)
        self.period, self.delay, self.radius = int(period), int(delay), int(radius)
        self.trials: List[Dict[str, Any]] = []
        self.pending: Optional[Dict[str, Any]] = None
        self.count = 0

    def before_step(self, t: int) -> None:
        w = self.world
        if t % self.period == 0:
            sym = self.rewarded if self.count % 2 == 0 else self.decoy
            self.count += 1
            w.send_symbol(sym)
            spot = (w.x, w.y)
            if sym == self.rewarded:
                w.schedule_food(spot[0], spot[1], self.delay)
            self.pending = {"tick": t, "symbol": sym, "spot": spot, "reached": None}
        p = self.pending
        if p is not None and t - p["tick"] == self.delay:
            dx, dy = w.delta(w.x, w.y, p["spot"][0], p["spot"][1])
            p["reached"] = abs(dx) + abs(dy) <= self.radius
            self.trials.append(p)
            self.pending = None

    def summary(self, quarters: int = 4) -> Dict[str, Any]:
        out = {}
        for sym in (self.rewarded, self.decoy):
            tr = [x["reached"] for x in self.trials if x["symbol"] == sym]
            k = max(1, len(tr) // quarters)
            out[str(sym)] = {"n": len(tr), "rate": round(sum(tr) / float(max(1, len(tr))), 4),
                             "rate_q": [round(sum(tr[i * k:(i + 1) * k]) / float(max(1, len(tr[i * k:(i + 1) * k]))), 4)
                                        for i in range(quarters)]}
        out["rewarded"], out["decoy"] = self.rewarded, self.decoy
        return out
