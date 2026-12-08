"""Save / load the learned brain of ARTIM v2 (versioned, update-proof).

File = one ``.npz`` holding

* ``header``  - a JSON text (format_version, app version, genome, layer layout,
  hyper-parameters, curriculum level, stats);
* ``p__<name>`` - the weights (float64, exact), ``s__<name>`` the slow
  (consolidation) copy, ``m__/v__<name>`` the optimiser state (optional).

Rules
-----
* Writes are atomic: a temp file in the same folder, then ``os.replace``.
* Files are never overwritten by autosave: manual saves have unique,
  time-stamped names; autosaves rotate only among themselves.
* Old files load through the ``MIGRATIONS`` chain (``vN -> vN+1``).
* If the architecture / sensor layout of the program changed, every weight that
  still fits is loaded (partially if only a dimension grew) and only the new
  parts start fresh. :class:`BrainLoadReport` says what happened, in Persian.
* A corrupt or unknown file raises :class:`BrainFileError` (Persian message)
  *before* anything is changed; the current brain stays untouched.

Default folder: ``%USERPROFILE%\\Documents\\ARTIM_brains`` on Windows,
``~/ARTIM_brains`` elsewhere (outside the program folder on purpose, so
updating or replacing the program never touches saved brains).
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.version import __version__

FORMAT_NAME = "artim-brain"
FORMAT_VERSION = 1
AUTOSAVE_SUBDIR = "autosaves"
SHIPPED_BRAIN = os.path.join("brains", "v2_trained.npz")


class BrainFileError(Exception):
    """The file cannot be used. The message is shown to the user (Persian)."""


# ------------------------------------------------------------------ folders
def default_brain_dir(create: bool = True) -> str:
    """Folder for the user's brains, outside the program folder."""
    override = os.environ.get("ARTIM_BRAINS_DIR")
    if override:
        path = override
    elif sys.platform.startswith("win"):
        home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
        path = os.path.join(home, "Documents", "ARTIM_brains")
    else:
        path = os.path.join(os.path.expanduser("~"), "ARTIM_brains")
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def _stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _unique(path: str) -> str:
    base, ext = os.path.splitext(path)
    candidate, n = path, 1
    while os.path.exists(candidate):
        n += 1
        candidate = "%s_%d%s" % (base, n, ext)
    return candidate


def new_manual_path(level: int = 0, directory: Optional[str] = None) -> str:
    directory = directory or default_brain_dir()
    os.makedirs(directory, exist_ok=True)
    return _unique(os.path.join(directory, "artim_brain_%s_L%d.npz" % (_stamp(), int(level))))


def list_autosaves(directory: Optional[str] = None) -> List[str]:
    folder = os.path.join(directory or default_brain_dir(), AUTOSAVE_SUBDIR)
    if not os.path.isdir(folder):
        return []
    names = [n for n in os.listdir(folder) if n.startswith("autosave_") and n.endswith(".npz")]
    return [os.path.join(folder, n) for n in sorted(names)]


# ------------------------------------------------------------------- header
def build_header(runner) -> Dict[str, Any]:
    b, w = runner.brain, runner.world
    lives = list(runner.lives)
    hyper = {"learning": bool(b.learning), "adam_t": int(b.adam_t)}
    hyper.update({k: v for k, v in runner.cfg.items()
                  if isinstance(v, (int, float, str, bool)) and str(k).startswith("v2_")})
    from cognition.v2.brain import HEADS, N_ACT

    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "app_version": __version__,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": "v2",
        "genome": dict(b.genome),
        "layout": {
            "obs_dim": int(b.obs_dim), "hidden": int(b.H), "wm_hidden": int(b.M), "n_act": int(N_ACT),
            "heads": [[name, int(n)] for name, n in HEADS], "eye_rays": int(b.genome["eye_rays"]),
            "params": {k: list(v.shape) for k, v in b.p.items()},
        },
        "hyper": hyper,
        "curriculum": {"level": int(w.level), "max_level": int(runner.max_level)},
        "stats": {"age": int(w.age), "lives": int(runner.life), "ticks": int(runner.tick),
                  "updates": int(b.updates), "best_life": max((int(r.get("lifespan", 0)) for r in lives), default=int(w.age))},
        "optional": {"slow_weights": b.slow is not None, "optimizer": True},
        # alpha.7: history of brain growth (optional; older files simply have none)
        "growth": {"events": list(getattr(runner, "growth_events", []))[-200:]},
    }


def write_brain(path: str, runner, include_optimizer: bool = True) -> str:
    """Atomically write the runner's brain to ``path`` and return it."""
    b = runner.brain
    header = build_header(runner)
    header["optional"]["optimizer"] = bool(include_optimizer)
    arrays: Dict[str, Any] = {"p__" + k: np.asarray(v, dtype=float) for k, v in b.p.items()}
    if b.slow is not None:
        arrays.update({"s__" + k: np.asarray(v, dtype=float) for k, v in b.slow.items()})
    if include_optimizer:
        arrays.update({"m__" + k: np.asarray(v, dtype=float) for k, v in b.adam_m.items()})
        arrays.update({"v__" + k: np.asarray(v, dtype=float) for k, v in b.adam_v.items()})
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, ".%s.%d.tmp" % (os.path.basename(path), os.getpid()))
    try:
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, header=np.array(json.dumps(header, ensure_ascii=False)), **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return path


def save_manual(runner, path: Optional[str] = None) -> str:
    return write_brain(path or new_manual_path(runner.world.level), runner)


def autosave(runner, keep: int = 5, directory: Optional[str] = None, tag: str = "autosave") -> str:
    """Write a rotating autosave; only ``autosave_*`` files are ever deleted."""
    folder = os.path.join(directory or default_brain_dir(), AUTOSAVE_SUBDIR)
    os.makedirs(folder, exist_ok=True)
    name = "autosave_%s.npz" % _stamp() if tag == "autosave" else "autosave_%s_%s.npz" % (_stamp(), tag)
    path = _unique(os.path.join(folder, name))
    write_brain(path, runner)
    old = list_autosaves(directory)
    for stale in old[: max(0, len(old) - max(1, int(keep)))]:
        try:
            os.remove(stale)
        except OSError:
            pass
    return path


# -------------------------------------------------------------- migrations
def _migrate_v0_to_v1(header: Dict[str, Any], arrays: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """v0 = the draft format of 2.0.0-alpha.4 development: ``meta`` + p__/s__ arrays."""
    meta = header.get("meta") or {}
    genome = dict(meta.get("genome") or {})
    shapes = {k[3:]: list(np.shape(v)) for k, v in arrays.items() if k.startswith("p__")}
    new = {
        "format": FORMAT_NAME, "format_version": 1, "app_version": meta.get("app_version", "2.0.0-alpha.4-dev"),
        "saved_at": meta.get("saved_at", ""), "kind": "v2", "genome": genome,
        "layout": {"obs_dim": int(meta.get("obs_dim", 0)), "hidden": int(genome.get("hidden", 0) or 0),
                   "wm_hidden": int(genome.get("wm_hidden", 0) or 0), "n_act": 0, "heads": [],
                   "eye_rays": int(genome.get("eye_rays", 7) or 7), "params": shapes},
        "hyper": {"learning": True, "adam_t": 0},
        "curriculum": {"level": int(meta.get("max_level", 0)), "max_level": int(meta.get("max_level", 0))},
        "stats": {"age": 0, "lives": int(meta.get("lives", 0)), "ticks": int(meta.get("ticks", 0)),
                  "updates": int(meta.get("updates", 0)), "best_life": 0},
        "optional": {"slow_weights": any(k.startswith("s__") for k in arrays), "optimizer": False},
    }
    return new, arrays


# vN -> vN+1. Add ``MIGRATIONS[1] = _migrate_v1_to_v2`` when the format changes again.
MIGRATIONS = {0: _migrate_v0_to_v1}


def read_brain_file(path: str) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Read + validate + migrate. Returns (header, arrays, migration notes)."""
    if not os.path.isfile(path):
        raise BrainFileError("فایل پیدا نشد: %s" % os.path.basename(path))
    try:
        with np.load(path, allow_pickle=False) as z:
            files = list(z.files)
            if "header" in files:
                header = json.loads(str(z["header"]))
            elif "meta" in files:
                header = {"format_version": 0, "meta": json.loads(str(z["meta"]))}
            else:
                raise BrainFileError("این فایل مغز ARTIM نیست (سرآیند ندارد).")
            arrays = {k: np.array(z[k]) for k in files if k[:3] in ("p__", "s__", "m__", "v__")}
    except BrainFileError:
        raise
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, json.JSONDecodeError, EOFError) as exc:
        raise BrainFileError("فایل خراب است یا خوانده نمی‌شود؛ مغز فعلی دست‌نخورده ماند. (%s)" % type(exc).__name__)
    if not isinstance(header, dict):
        raise BrainFileError("سرآیند فایل نامعتبر است؛ مغز فعلی دست‌نخورده ماند.")
    if header.get("format_version") != 0 and header.get("format") != FORMAT_NAME:
        raise BrainFileError("این فایل مغز ARTIM نیست.")
    try:
        version = int(header.get("format_version", -1))
    except (TypeError, ValueError):
        version = -1
    if version < 0:
        raise BrainFileError("نسخهٔ قالب فایل معلوم نیست؛ مغز فعلی دست‌نخورده ماند.")
    if version > FORMAT_VERSION:
        raise BrainFileError("این فایل با نسخهٔ جدیدتر برنامه ساخته شده (قالب %d). برنامه را به‌روز کنید؛ "
                             "فایل دست‌نخورده است." % version)
    notes: List[str] = []
    while version < FORMAT_VERSION:
        step = MIGRATIONS.get(version)
        if step is None:
            raise BrainFileError("راه تبدیل از قالب %d وجود ندارد." % version)
        header, arrays = step(header, arrays)
        notes.append("فایل از قالب %d به قالب %d تبدیل شد." % (version, version + 1))
        version += 1
    for key, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            raise BrainFileError("وزن‌های فایل شامل مقدار نامعتبر است (%s)؛ مغز فعلی دست‌نخورده ماند." % key[3:])
    if not any(k.startswith("p__") for k in arrays):
        raise BrainFileError("فایل هیچ وزنی ندارد.")
    if not isinstance(header.get("genome"), dict) or not header["genome"].get("eye_rays"):
        raise BrainFileError("طرح (ژنوم) مغز در فایل ناقص است.")
    return header, arrays, notes


# --------------------------------------------------------------------- load
class BrainLoadReport:
    def __init__(self) -> None:
        self.exact: List[str] = []
        self.partial: List[str] = []
        self.new: List[str] = []
        self.unused: List[str] = []
        self.notes: List[str] = []
        self.header: Dict[str, Any] = {}

    @property
    def fully_compatible(self) -> bool:
        return not (self.partial or self.new or self.unused)

    def summary_fa(self) -> str:
        h = self.header
        st, cur = h.get("stats") or {}, h.get("curriculum") or {}
        lines = ["مغز بارگذاری شد.",
                 "نسخهٔ برنامه هنگام ذخیره: %s" % h.get("app_version", "؟"),
                 "سطح جهان: %s" % cur.get("level", "؟"),
                 "تعداد زندگی‌ها: %s" % st.get("lives", "؟"),
                 "بهترین عمر: %s" % (st.get("best_life") or "نامعلوم")]
        lines.extend(self.notes)
        if self.fully_compatible:
            lines.append("همهٔ بخش‌های مغز (%d بخش) عیناً نگه داشته شد." % len(self.exact))
        else:
            lines.append("نگه داشته‌شده بدون تغییر: %d بخش." % len(self.exact))
            if self.partial:
                lines.append("نگه داشته‌شده به‌صورت جزئی چون ابعادش در نسخهٔ جدید فرق کرده: %s." % "، ".join(self.partial))
            if self.new:
                lines.append("بخش‌های تازه با مقدار اولیه شروع شدند: %s." % "، ".join(self.new))
            if self.unused:
                lines.append("بخش‌هایی که نسخهٔ جدید استفاده نمی‌کند (در فایل می‌مانند): %s." % "، ".join(self.unused))
        return "\n".join(lines)


def build_brain_from_file(runner, header: Dict[str, Any], arrays: Dict[str, Any], report: BrainLoadReport):
    """Make a new V2Brain for the *current* world from file data (no side effects)."""
    from cognition.v2.brain import V2Brain

    genome = dict(header["genome"])
    obs_dim = int(runner.world.obs_dim(int(genome["eye_rays"])))
    old_dim = int((header.get("layout") or {}).get("obs_dim") or obs_dim)
    if old_dim != obs_dim:
        report.notes.append("چیدمان حسگرها در این نسخه فرق کرده است: تعداد ورودی‌ها از %d به %d رسیده." % (old_dim, obs_dim))
    brain = V2Brain(obs_dim, genome, seed=runner.rng.randrange(2 ** 31), learning=bool(runner.cfg.get("v2_learning", True)))
    for prefix, target in (("p__", brain.p), ("s__", brain.slow), ("m__", brain.adam_m), ("v__", brain.adam_v)):
        if target is None:
            continue
        for name, cur in target.items():
            src = arrays.get(prefix + name)
            if src is None:
                if prefix == "p__":
                    report.new.append(name)
                elif prefix == "s__" and "p__" + name in arrays:
                    pass
                continue
            if src.shape == cur.shape:
                target[name] = src.astype(float).copy()
                if prefix == "p__":
                    report.exact.append(name)
            elif src.ndim == cur.ndim:
                sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, cur.shape))
                merged = cur.copy()
                merged[sl] = src[sl]
                target[name] = merged
                if prefix == "p__":
                    report.partial.append(name)
            elif prefix == "p__":
                report.new.append(name)
    if brain.slow is not None:
        for name in brain.slow:  # no slow copy in the file -> start the anchor at the loaded weights
            if "s__" + name not in arrays:
                brain.slow[name] = brain.p[name].copy()
    report.unused = sorted(k[3:] for k in arrays if k.startswith("p__") and k[3:] not in brain.p)
    stats = header.get("stats") or {}
    brain.updates = int(stats.get("updates", 0) or 0)
    brain.adam_t = int((header.get("hyper") or {}).get("adam_t", 0) or 0) if "m__Wx" in arrays else 0
    return brain


def load_into_runner(runner, path: str, restore_level: bool = True) -> BrainLoadReport:
    """Validate, migrate and install a brain; on any error nothing changes."""
    report = BrainLoadReport()
    header, arrays, notes = read_brain_file(path)
    report.header, report.notes = header, list(notes)
    try:
        brain = build_brain_from_file(runner, header, arrays, report)
    except BrainFileError:
        raise
    except Exception as exc:  # noqa: BLE001 - never leave the runner half-changed
        raise BrainFileError("ساخت مغز از این فایل ممکن نشد؛ مغز فعلی دست‌نخورده ماند. (%s)" % type(exc).__name__)
    runner.brain = brain
    runner.growth_events = [dict(e) for e in ((header.get("growth") or {}).get("events") or []) if isinstance(e, dict)]
    runner.last_growth_tick = runner.tick  # the minimum gap counts from the load
    runner._reset_growth_window()
    cur = header.get("curriculum") or {}
    if restore_level:
        level = int(cur.get("level", runner.world.level) or 0)
        runner.set_level(level, "brain_loaded")
        runner.max_level = max(runner.max_level, int(cur.get("max_level", level) or level))
    runner.world.respawn()
    runner.life += 1
    runner._life = runner._life_start()
    return report
