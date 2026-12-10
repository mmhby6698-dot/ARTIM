"""Save / load the learned brain of ARTIM v2 (versioned, update-proof).

File = one ``.npz`` holding

* ``header``  - a JSON text (format_version, app version, genome, layer layout,
  hyper-parameters, curriculum level, stats);
* ``p__<name>`` - the weights (float64, exact), ``s__<name>`` the slow
  (consolidation) copy, ``m__/v__<name>`` the optimiser state (optional).
* ``n__mu / n__var / n__count`` - running input statistics (alpha.10; optional,
  a file without them starts neutral: mean 0, variance 1).
* ``e__<field>`` - the episodic memory (format 2, alpha.8; optional): the
  remembered windows flattened step by step plus one row per event.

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
FORMAT_VERSION = 2  # 2 = alpha.8: optional episodic memory (alpha.8 also had a reward head, removed in alpha.9)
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
        "kind": getattr(b, "kind", "v2"),
        "genome": dict(b.genome),
        "layout": {
            "obs_dim": int(b.obs_dim), "hidden": int(b.H), "wm_hidden": int(b.M), "n_act": int(N_ACT),
            "heads": [[name, int(n)] for name, n in HEADS], "eye_rays": int(b.genome["eye_rays"]),
            "params": ({k: list(v.shape) for k, v in b.weight_arrays().items()}
                       if hasattr(b, "weight_arrays") else {k: list(v.shape) for k, v in b.p.items()}),
        },
        "hyper": hyper,
        "curriculum": {"level": int(w.level), "max_level": int(runner.max_level)},
        "stats": {"age": int(w.age), "lives": int(runner.life), "ticks": int(runner.tick),
                  "updates": int(b.updates), "best_life": max((int(r.get("lifespan", 0)) for r in lives), default=int(w.age))},
        "optional": {"slow_weights": b.slow is not None, "optimizer": True},
        # alpha.7: history of brain growth (optional; older files simply have none)
        "growth": {"events": list(getattr(runner, "growth_events", []))[-200:]},
        "episodic": {"events": len(getattr(b, "episodic", []) or [])},
    }


def write_brain(path: str, runner, include_optimizer: bool = True) -> str:
    """Atomically write the runner's brain to ``path`` and return it."""
    b = runner.brain
    header = build_header(runner)
    header["optional"]["optimizer"] = bool(include_optimizer)
    if getattr(b, "kind", "v2") == "bio":
        raise BrainFileError("مغز شبیه مغز زنده در این نسخه حذف شده و دیگر ذخیره نمی‌شود.")
    arrays = {"p__" + k: np.asarray(v, dtype=float) for k, v in b.p.items()}
    if b.slow is not None:
        arrays.update({"s__" + k: np.asarray(v, dtype=float) for k, v in b.slow.items()})
    if include_optimizer:
        arrays.update({"m__" + k: np.asarray(v, dtype=float) for k, v in b.adam_m.items()})
        arrays.update({"v__" + k: np.asarray(v, dtype=float) for k, v in b.adam_v.items()})
    arrays.update(pack_episodic(getattr(b, "episodic", []) or [], b.obs_dim, b.H))
    if getattr(b, "obs_count", 0):
        arrays.update({"n__mu": np.asarray(b.obs_mu, dtype=float), "n__var": np.asarray(b.obs_var, dtype=float),
                       "n__count": np.array([int(b.obs_count)], dtype=np.int64)})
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


# Parts that alpha.8 wrote into format 2 and alpha.9 no longer uses (ignored on load).
REMOVED_PARAMS = {"wr", "br"}


# --------------------------------------------------------- episodic memory
_STEP_FIELDS = ("x", "a_prev", "a", "a_vec", "r", "r_ext", "err", "done", "next_x")


def pack_episodic(episodic, obs_dim: int, hidden: int) -> Dict[str, Any]:
    """Flatten the episodic memory into ``e__*`` arrays (empty memory -> no arrays)."""
    if not episodic:
        return {}
    from cognition.v2.brain import HEADS, N_ACT

    steps = [tr for e in episodic for tr in e["win"]]
    D = int(obs_dim)
    out = {
        "e__len": np.array([len(e["win"]) for e in episodic], dtype=np.int64),
        "e__x": np.array([np.asarray(tr["x"], dtype=float) for tr in steps]).reshape(len(steps), D),
        "e__a_prev": np.array([np.asarray(tr["a_prev"], dtype=float) for tr in steps]).reshape(len(steps), N_ACT),
        "e__a": np.array([list(tr["a"]) for tr in steps], dtype=np.int64).reshape(len(steps), len(HEADS)),
        "e__a_vec": np.array([np.asarray(tr["a_vec"], dtype=float) for tr in steps]).reshape(len(steps), N_ACT),
        "e__r": np.array([float(tr.get("r", 0.0)) for tr in steps]),
        "e__r_ext": np.array([float(tr.get("r_ext", 0.0)) for tr in steps]),
        "e__err": np.array([float(tr.get("err", 0.0)) for tr in steps]),
        "e__done": np.array([bool(tr.get("done", False)) for tr in steps]),
        "e__has_next": np.array([tr.get("next_x") is not None for tr in steps]),
        "e__next_x": np.array([np.asarray(tr["next_x"] if tr.get("next_x") is not None else tr["x"], dtype=float)
                               for tr in steps]).reshape(len(steps), D),
        "e__h0": np.array([np.asarray(e["h0"], dtype=float) for e in episodic]).reshape(len(episodic), int(hidden)),
        "e__boot": np.array([float(e["boot"]) for e in episodic]),
        "e__key": np.array([np.asarray(e["key"], dtype=float) for e in episodic]).reshape(len(episodic), D),
        "e__surprise": np.array([float(e["surprise"]) for e in episodic]),
    }
    return out


def unpack_episodic(arrays: Dict[str, Any], obs_dim: int, hidden: int) -> Optional[List[Dict[str, Any]]]:
    """Rebuild the episodic memory; None if the file has none or it does not fit this brain."""
    if "e__len" not in arrays:
        return None
    try:
        lens = [int(n) for n in arrays["e__len"]]
        if arrays["e__x"].shape[1] != int(obs_dim) or arrays["e__h0"].shape[1] != int(hidden):
            return None
        out, i = [], 0
        for j, n in enumerate(lens):
            win = []
            for t in range(i, i + n):
                win.append({"x": arrays["e__x"][t].astype(float), "a_prev": arrays["e__a_prev"][t].astype(float),
                            "a": tuple(int(a) for a in arrays["e__a"][t]), "a_vec": arrays["e__a_vec"][t].astype(float),
                            "r": float(arrays["e__r"][t]), "r_ext": float(arrays["e__r_ext"][t]),
                            "err": float(arrays["e__err"][t]), "done": bool(arrays["e__done"][t]),
                            "next_x": arrays["e__next_x"][t].astype(float) if bool(arrays["e__has_next"][t]) else None})
            i += n
            out.append({"win": win, "h0": arrays["e__h0"][j].astype(float), "boot": float(arrays["e__boot"][j]),
                        "key": arrays["e__key"][j].astype(float), "surprise": float(arrays["e__surprise"][j])})
        return out
    except (KeyError, IndexError, ValueError):
        return None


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


def _migrate_v1_to_v2(header: Dict[str, Any], arrays: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """v1 (alpha.4 .. alpha.7) -> v2 (alpha.8): mark the format and record an empty episodic
    memory. alpha.8 stored a reward head (wr, br) in format 2; alpha.9 removed it again, and a
    stored reward head is simply ignored (listed as unused), so every brain loads unchanged."""
    header = dict(header)
    header["format_version"] = 2
    m = int(np.shape(arrays["p__bm1"])[0]) if "p__bm1" in arrays else int((header.get("layout") or {}).get("wm_hidden") or 0)
    arrays = dict(arrays)
    if m > 0 and "p__wr" not in arrays:
        arrays["p__wr"] = np.zeros(m)
        arrays["p__br"] = np.zeros(1)
        if any(k.startswith("s__") for k in arrays):
            arrays["s__wr"], arrays["s__br"] = np.zeros(m), np.zeros(1)
        if any(k.startswith("m__") for k in arrays):
            arrays["m__wr"], arrays["m__br"] = np.zeros(m), np.zeros(1)
            arrays["v__wr"], arrays["v__br"] = np.zeros(m), np.zeros(1)
    layout = dict(header.get("layout") or {})
    params = dict(layout.get("params") or {})
    if m > 0:
        params.update({"wr": [m], "br": [1]})
    layout["params"] = params
    header["layout"] = layout
    header.setdefault("episodic", {"events": 0})
    return header, arrays


# vN -> vN+1. Add ``MIGRATIONS[2] = _migrate_v2_to_v3`` when the format changes again.
MIGRATIONS = {0: _migrate_v0_to_v1, 1: _migrate_v1_to_v2}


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
            arrays = {k: np.array(z[k]) for k in files if k[:3] in ("p__", "s__", "m__", "v__", "e__", "n__")}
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
        if h.get("kind") == "bio":
            lines = ["این فایل مغز شبیه مغز زنده است و در این نسخه دیگر پشتیبانی نمی‌شود."]
            return "\n".join(lines)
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
    """Make a new brain for the *current* world from file data (no side effects)."""
    kind = str(header.get("kind") or "v2")
    if kind == "bio":
        raise BrainFileError(
            "این فایل مغز شبیه مغز زنده است. آن بخش از برنامه حذف شده و دیگر باز نمی‌شود."
        )
    genome = dict(header["genome"])
    obs_dim = int(runner.world.obs_dim(int(genome["eye_rays"])))
    old_dim = int((header.get("layout") or {}).get("obs_dim") or obs_dim)
    if old_dim != obs_dim:
        report.notes.append("چیدمان حسگرها در این نسخه فرق کرده است: تعداد ورودی‌ها از %d به %d رسیده. "
                            "ورودی‌های تازه با وزن صفر شروع می‌شوند تا رفتار قبلی مغز عوض نشود." % (old_dim, obs_dim))
    learning = bool(runner.cfg.get("v2_learning", True))
    seed = runner.rng.randrange(2 ** 31)

    from cognition.v2.brain import V2Brain
    # alpha.10: files from before the learning aids keep exactly the behaviour they were trained with
    for key in ("obs_norm", "adv_norm"):
        genome.setdefault(key, False)
    brain = V2Brain(obs_dim, genome, seed=seed, learning=learning)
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
                # Growing obs_dim (or hidden): start from ZEROS so new input columns
                # do not inject random noise into a trained policy.
                sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, cur.shape))
                merged = np.zeros_like(cur)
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
    report.unused = sorted(k[3:] for k in arrays if k.startswith("p__") and k[3:] not in brain.p
                           and k[3:] not in REMOVED_PARAMS)
    stats = header.get("stats") or {}
    brain.updates = int(stats.get("updates", 0) or 0)
    brain.adam_t = int((header.get("hyper") or {}).get("adam_t", 0) or 0) if "m__Wx" in arrays else 0
    if "n__mu" in arrays and np.ndim(arrays["n__mu"]) == 1:
        src_mu = arrays["n__mu"].astype(float)
        src_var = arrays.get("n__var")
        if src_var is None or np.shape(src_var) != np.shape(src_mu):
            report.notes.append("آمار ورودی‌های این فایل ناقص بود و از نو شروع شد.")
        else:
            src_var = src_var.astype(float)
            if src_mu.shape[0] == brain.obs_dim:
                brain.obs_mu = src_mu.copy()
                brain.obs_var = src_var.copy()
                brain.obs_count = int(np.asarray(arrays.get("n__count", [0])).reshape(-1)[0])
            elif src_mu.shape[0] < brain.obs_dim:
                brain.obs_mu = np.zeros(brain.obs_dim)
                brain.obs_var = np.ones(brain.obs_dim)
                brain.obs_mu[: src_mu.shape[0]] = src_mu
                brain.obs_var[: src_var.shape[0]] = src_var
                brain.obs_count = int(np.asarray(arrays.get("n__count", [0])).reshape(-1)[0])
                report.notes.append("آمار ورودی‌های قدیمی نگه داشته شد؛ ورودی‌های تازه از صفر شروع شدند.")
            else:
                report.notes.append("آمار ورودی‌های این فایل با حسگرهای این نسخه جور نبود و از نو شروع شد.")
    episodic = unpack_episodic(arrays, brain.obs_dim, brain.H)
    if episodic is not None:
        brain.episodic = episodic
        report.notes.append("حافظهٔ رویدادها: %d رویداد به یاد آورده شد." % len(episodic))
    elif "e__len" in arrays:
        report.notes.append("حافظهٔ رویدادهای این فایل با این مغز جور نبود و کنار گذاشته شد؛ بقیهٔ مغز سالم است.")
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
    runner.brain = brain  # selected organism
    runner.growth_events = [dict(e) for e in ((header.get("growth") or {}).get("events") or []) if isinstance(e, dict)]
    runner.last_growth_tick = runner.tick  # the minimum gap counts from the load
    runner._reset_growth_window()
    runner.apply_feature_config()  # a config switch (if set) wins over the file's genome
    cur = header.get("curriculum") or {}
    if restore_level:
        level = int(cur.get("level", runner.world.level) or 0)
        runner.max_level = max(runner.max_level, int(cur.get("max_level", level) or level), level)
        runner.set_level(level, "brain_loaded")
    sel = getattr(runner, "selected", 0)
    runner.world.respawn(runner.world.orgs[sel])
    if hasattr(runner, "lives_per_org"):
        runner.lives_per_org[sel] += 1
        if sel == 0:
            runner.life = runner.lives_per_org[0]
        runner._lives_cur[sel] = runner._life_start(sel)
    else:
        runner.life += 1
        runner._life = runner._life_start()
    return report
