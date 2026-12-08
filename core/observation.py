"""Observation-only metrics (v0.16).

Everything here is read *after* a tick and written into its own counters. No
part of the engine's reproduction, reseeding, gating or mutation reads these
numbers — they exist only for the panel, logs and experiments.

* edge time: share of organism-ticks spent on / near the *former* borders
  (on a torus there are no borders; a uniform population gives the baseline
  shares ``edge_baseline`` / ``band_baseline``);
* species Shannon entropy H and effective number e^H;
* STM memory reads / writes (connections actually reading a slot, slots that
  actually changed);
* prediction error of the predict_* heads versus a naive "same as last tick"
  baseline;
* signal-response: does an organism change its movement more often when it
  senses a signal than when it does not? (rates + Pearson r).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable

__all__ = ["ObservationRecorder", "shannon"]


def shannon(labels: Iterable[Any]) -> Dict[str, float]:
    counts = Counter(labels)
    total = float(sum(counts.values()))
    if total <= 0:
        return {"H": 0.0, "eH": 0.0, "richness": 0}
    h = 0.0
    for value in counts.values():
        p = value / total
        h -= p * math.log(p)
    return {"H": h, "eH": math.exp(h), "richness": len(counts)}


class _Pearson:
    __slots__ = ("n", "sx", "sy", "sxx", "syy", "sxy")

    def __init__(self) -> None:
        self.n = 0
        self.sx = self.sy = self.sxx = self.syy = self.sxy = 0.0

    def add(self, x: float, y: float) -> None:
        self.n += 1
        self.sx += x
        self.sy += y
        self.sxx += x * x
        self.syy += y * y
        self.sxy += x * y

    def r(self):
        if self.n < 3:
            return None
        vx = self.n * self.sxx - self.sx * self.sx
        vy = self.n * self.syy - self.sy * self.sy
        if vx <= 1e-12 or vy <= 1e-12:
            return None
        return (self.n * self.sxy - self.sx * self.sy) / math.sqrt(vx * vy)

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}

    def load(self, data):
        for key in self.__slots__:
            setattr(self, key, type(getattr(self, key))(data.get(key, 0) or 0))


class ObservationRecorder:
    KEYS = ("organism_ticks", "edge_ticks", "band_ticks", "stm_reads", "stm_writes",
            "pred_n", "pred_err_sum", "base_err_sum",
            "sig_on_n", "sig_on_change", "sig_off_n", "sig_off_change",
            "human_on_n", "human_on_change")

    def __init__(self, band: int = 2) -> None:
        self.band = max(0, int(band))
        self.reset()

    def reset(self) -> None:
        self.totals: Dict[str, float] = {key: 0 for key in self.KEYS}
        self.signal_corr = _Pearson()
        self.human_corr = _Pearson()

    # ---------------------------------------------------------------- tick
    def observe(self, engine) -> None:
        env = engine.env
        topo = getattr(env, "topology", None)
        t = self.totals
        band = self.band
        for organism in engine.organisms:
            if not organism.alive:
                continue
            t["organism_ticks"] += 1
            if topo is not None:
                edge = topo.edge_distance(organism.x, organism.y)
            else:
                edge = min(organism.x, env.width - 1 - organism.x, organism.y, env.height - 1 - organism.y)
            if edge <= 0:
                t["edge_ticks"] += 1
            if edge <= band:
                t["band_ticks"] += 1
            brain = organism.cognition
            t["stm_reads"] += int(getattr(brain, "stm_reads_tick", 0) or 0)
            t["stm_writes"] += int(getattr(brain, "stm_writes_tick", 0) or 0)
            if getattr(brain, "_pred_ready", False):
                t["pred_n"] += 1
                t["pred_err_sum"] += float(getattr(brain, "_pred_err_mean", 0.0) or 0.0)
                t["base_err_sum"] += float(getattr(brain, "_base_err_mean", 0.0) or 0.0)
            prev = getattr(organism, "obs_prev_move", None)
            move = getattr(organism, "obs_move", None)
            if prev is None or move is None:
                continue
            changed = 1.0 if tuple(prev) != tuple(move) else 0.0
            signal = float(getattr(organism, "obs_signal", 0.0) or 0.0)
            human = float(getattr(organism, "obs_human", 0.0) or 0.0)
            self.signal_corr.add(signal, changed)
            self.human_corr.add(human, changed)
            if signal > 0:
                t["sig_on_n"] += 1
                t["sig_on_change"] += changed
            else:
                t["sig_off_n"] += 1
                t["sig_off_change"] += changed
            if human > 0:
                t["human_on_n"] += 1
                t["human_on_change"] += changed

    # -------------------------------------------------------------- report
    def summary(self, engine=None) -> Dict[str, Any]:
        t = self.totals
        ticks = max(1.0, float(t["organism_ticks"]))
        out: Dict[str, Any] = {
            "organism_ticks": int(t["organism_ticks"]),
            "edge_time_pct": round(100.0 * t["edge_ticks"] / ticks, 3),
            "edge_band_pct": round(100.0 * t["band_ticks"] / ticks, 3),
            "stm_reads": int(t["stm_reads"]),
            "stm_writes": int(t["stm_writes"]),
            "stm_reads_per_org_tick": round(t["stm_reads"] / ticks, 5),
            "stm_writes_per_org_tick": round(t["stm_writes"] / ticks, 5),
            "pred_samples": int(t["pred_n"]),
        }
        if t["pred_n"]:
            pred = t["pred_err_sum"] / t["pred_n"]
            base = t["base_err_sum"] / t["pred_n"]
            out["pred_err_mean"] = round(pred, 5)
            out["baseline_err_mean"] = round(base, 5)
            out["pred_vs_baseline"] = round(pred / base, 4) if base > 1e-9 else None
        else:
            out["pred_err_mean"] = out["baseline_err_mean"] = out["pred_vs_baseline"] = None
        on, off = t["sig_on_n"], t["sig_off_n"]
        out["signal_samples"] = int(on)
        out["change_rate_with_signal"] = round(t["sig_on_change"] / on, 5) if on else None
        out["change_rate_without_signal"] = round(t["sig_off_change"] / off, 5) if off else None
        r = self.signal_corr.r()
        out["signal_response_r"] = round(r, 5) if r is not None else None
        hn = t["human_on_n"]
        out["human_samples"] = int(hn)
        out["change_rate_with_human"] = round(t["human_on_change"] / hn, 5) if hn else None
        hr = self.human_corr.r()
        out["human_response_r"] = round(hr, 5) if hr is not None else None
        if engine is not None:
            env = engine.env
            w, h = env.width, env.height
            cells = float(w * h)
            band = self.band
            inner_w, inner_h = max(0, w - 2), max(0, h - 2)
            out["edge_baseline_pct"] = round(100.0 * (cells - inner_w * inner_h) / cells, 3)
            iw, ih = max(0, w - 2 * (band + 1)), max(0, h - 2 * (band + 1))
            out["band_baseline_pct"] = round(100.0 * (cells - iw * ih) / cells, 3)
            labels = [o.species_signature for o in engine.organisms if o.alive]
            div = shannon(labels)
            out["species_H"] = round(div["H"], 4)
            out["species_eH"] = round(div["eH"], 4)
            out["species_richness"] = div["richness"]
            out["topology"] = getattr(env, "topology_mode", "bounded")
            out["move_stats"] = dict(getattr(env, "move_stats", {}) or {})
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"band": self.band, "totals": dict(self.totals), "signal_corr": self.signal_corr.to_dict(),
                "human_corr": self.human_corr.to_dict()}

    def load(self, data: Dict[str, Any]) -> None:
        data = data or {}
        self.band = int(data.get("band", self.band))
        for key in self.KEYS:
            self.totals[key] = (data.get("totals") or {}).get(key, 0) or 0
        self.signal_corr.load(data.get("signal_corr") or {})
        self.human_corr.load(data.get("human_corr") or {})
