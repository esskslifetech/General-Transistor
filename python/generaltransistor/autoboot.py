"""Headless Pop!_OS boot from the real USB capture, with a learned policy.

The boot configuration is chosen by a *cost-aware fractional Thompson search*:

* every (accelerator, vCPU count, RAM) candidate owns a Beta posterior over
  its probability of reaching a usable desktop;
* a trial that gets most of the way there (kernel alive, systemd started,
  framebuffer became a desktop) contributes a fractional reward instead of a
  hard zero, so one unlucky timeout does not bury a good configuration;
* candidates that fail before QEMU even starts (unsupported WHPX, missing
  firmware) are masked out with a large virtual failure count;
* the Thompson sample is reduced by a small expected-time penalty, so a
  configuration that is only marginally more likely to boot does not win over
  one that gets there twice as fast.

Everything in this module is measured.  A visual success means the guest
framebuffer became desktop-like; a verified success also requires a boot
marker in the guest's serial/QEMU log.  The two are reported separately.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE = ROOT / "reports" / "boot_autotune.json"
DEFAULT_LOGS = ROOT / "reports" / "boot_logs"
DEFAULT_SCREENSHOTS = ROOT / "reports" / "boot_screens"
DEFAULT_CAPTURE = ROOT / "reports" / "usb_head.bin"

ALGORITHM = "cost-aware-fractional-thompson-v1"
STATE_VERSION = 1

# ---------------------------------------------------------------------------
# Candidate configurations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootConfig:
    accel: str = "whpx"
    cpus: int = 4
    ram_mb: int = 4608

    @property
    def key(self) -> str:
        return f"{self.accel}/{self.cpus}c/{self.ram_mb}m"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def host_memory_mb() -> int:
    """Physical RAM in MiB, using the same probe the native core prefers."""
    try:
        from .capi import probe_system

        info = probe_system()
        total = int(info.get("total_ram_bytes") or 0)
        if total > 0:
            return total // (1 << 20)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys) // (1 << 20)
        except Exception:
            pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE")) // (1 << 20)
    except (AttributeError, OSError, ValueError):
        return 0


def default_ram_options(host_mb: int | None = None) -> list[int]:
    """Live-initrd-safe RAM sizes that still leave the host room to breathe."""
    host = host_mb if host_mb is not None else host_memory_mb()
    options = [4096, 4608]
    if host <= 0 or host >= 12288:
        options.append(5120)
    limit = int(host * 0.62) if host else 5120
    out = sorted({m for m in options if m <= limit})
    # 4096 is the documented floor; never generate a grid that omits it.
    if not out:
        out = [4096]
    return out


def default_cpu_options(logical: int | None = None) -> list[int]:
    logical = max(1, int(logical if logical is not None else (os.cpu_count() or 1)))
    # Two vCPUs is the minimum worth trying; the host's full logical count is
    # the upper bound because QEMU otherwise time-slices more vCPUs than the
    # machine can retire in parallel.
    out = {2 if logical >= 2 else 1, logical}
    if logical >= 6:
        out.add(max(2, logical // 2))
    return sorted(out)


def candidate_grid(accels: Iterable[str], cpus: Iterable[int],
                   rams: Iterable[int]) -> list[BootConfig]:
    clean_accels = []
    for a in accels:
        a = str(a).strip().lower()
        if a in ("whpx", "tcg") and a not in clean_accels:
            clean_accels.append(a)
    clean_cpus = sorted({max(1, int(c)) for c in cpus})
    clean_rams = sorted({max(2048, int(r)) for r in rams})
    return [BootConfig(a, c, r)
            for a in clean_accels for c in clean_cpus for r in clean_rams]


# ---------------------------------------------------------------------------
# Root-cause classification
# ---------------------------------------------------------------------------

# (regex, code, hard) - hard failures are masked out of future selection.
_FAILURES: tuple[tuple[str, str, bool], ...] = (
    (r"efi stub: error: failed to decompress", "kernel-decompress", True),
    (r"zstd-compressed data is corrupt", "kernel-decompress", True),
    (r"efi stub: error: failed to load kernel", "kernel-load", True),
    (r"kernel panic", "kernel-panic", False),
    (r"no bootable device", "no-bootable-device", True),
    (r"boot failed: not a bootable disk", "no-bootable-device", True),
    (r"grub rescue", "grub-rescue", False),
    (r"error: unknown filesystem", "grub-unknown-fs", True),
    (r"error: file .* not found", "grub-file-missing", True),
    (r"whpx: (failed|error)", "whpx-failed", True),
    (r"could not access kvm", "kvm-unavailable", True),
    (r"qemu-system-x86_64: -accel .* (failed|not supported)", "accel-rejected", True),
    (r"qemu: could not initialize whpx", "whpx-failed", True),
    (r"failed to setup whpx", "whpx-failed", True),
)

_SUCCESS: tuple[tuple[str, float], ...] = (
    (r"reached target graphical interface", 1.00),
    (r"reached target multi-user system", 0.95),
    (r"started gnome display manager", 0.95),
    (r"started gdm", 0.90),
    (r"systemd\[1\]: startup finished", 0.85),
    (r"pop!_os.*(desktop|login)", 0.80),
    (r"login:", 0.70),
)

_PROGRESS: tuple[tuple[str, float], ...] = (
    (r"linux version", 0.12),
    (r"efi stub: booting linux kernel", 0.10),
    (r"efi stub: using physical address", 0.05),
    (r"systemd\[1\]:", 0.18),
    (r"reached target", 0.12),
    (r"started .*", 0.10),
    (r"mounting .*", 0.08),
    (r"pop!_os", 0.06),
    (r"plymouth", 0.06),
    (r"casper", 0.12),
)


def classify_boot(text: str, elapsed_s: float, *, visual: bool = False,
                  exited: bool = False, timed_out: bool = False) -> dict[str, Any]:
    """Grade a boot attempt from its logs plus the framebuffer observation.

    The grade is the fractional reward fed to the policy.  It is deliberately
    conservative: only a log-confirmed desktop reaches 1.0.
    """
    low = (text or "").lower()
    failure = None
    hard = False
    for pattern, code, is_hard in _FAILURES:
        if re.search(pattern, low):
            failure, hard = code, is_hard
            if is_hard:
                break

    verified = False
    marker_score = 0.0
    markers: list[str] = []
    for pattern, weight in _SUCCESS:
        if re.search(pattern, low):
            markers.append(pattern)
            marker_score = max(marker_score, weight)
    verified = marker_score >= 0.90 and not failure

    progress = min(1.0, marker_score * 0.7 + min(elapsed_s / 600.0, 0.15))
    for pattern, weight in _PROGRESS:
        if re.search(pattern, low):
            progress = min(1.0, progress + weight)
            if len(markers) < 12:
                markers.append(pattern)

    if verified:
        grade = 1.0
        failure = None
    elif visual and not failure:
        grade = 0.85
    elif visual and failure:
        # A desktop-looking frame plus a failure line is ambiguous; keep the
        # visual evidence but do not let it masquerade as a clean boot.
        grade = 0.55
    elif timed_out:
        grade = 0.42 if progress >= 0.45 else 0.18 if progress >= 0.20 else 0.08
    elif exited:
        grade = 0.02
    else:
        grade = 0.10

    return {
        "verified": verified,
        "visual": bool(visual),
        "failure": failure,
        "hard_failure": bool(hard and not verified),
        "progress": round(progress, 3),
        "grade": round(grade, 3),
        "markers": markers[:12],
    }


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


def _prior(cfg: BootConfig, host_mb: int) -> tuple[float, float, float]:
    """(alpha, beta, expected_seconds) before any observation on this host."""
    # WHPX is the documented hardware path.  TCG is the compatible fallback
    # and is much slower, so it gets a lower success prior and a longer time.
    if cfg.accel == "whpx":
        alpha, beta, seconds = 2.4, 1.4, 160.0
    else:
        alpha, beta, seconds = 1.3, 1.7, 430.0

    # The live initrd is the tight resource.  Below 4608 MiB the prior is
    # pessimistic; 4608 is the value the project's own boot record uses.
    if cfg.ram_mb >= 4608:
        alpha += 0.6
    else:
        beta += 0.5

    # Four vCPUs help the decompressor and systemd, but adding more vCPUs than
    # the host can retire only adds preemption on this class of machine.
    logical = max(1, os.cpu_count() or 1)
    if cfg.cpus >= min(4, logical):
        alpha += 0.2
    elif cfg.cpus > logical:
        beta += 0.4

    if host_mb and cfg.ram_mb > host_mb * 0.75:
        beta += 0.8
    return alpha, beta, seconds


@dataclass
class CandidateStats:
    alpha: float
    beta: float
    trials: int = 0
    successes: int = 0
    mean_seconds: float = 0.0
    best_grade: float = 0.0
    hard_failures: int = 0
    last: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_success(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mean_success"] = round(self.mean_success, 4)
        return d


class AdaptiveBootSearch:
    """Cost-aware fractional Thompson sampling over boot configurations."""

    def __init__(self, candidates: Iterable[BootConfig], *,
                 state: dict[str, Any] | None = None,
                 seed: int = 20261124,
                 exploration: float = 0.12,
                 time_penalty: float = 0.10,
                 host_mb: int | None = None):
        self.candidates = list(candidates)
        if not self.candidates:
            raise ValueError("at least one boot candidate is required")
        self.host_mb = host_mb if host_mb is not None else host_memory_mb()
        self.seed = int(seed)
        self.exploration = float(exploration)
        self.time_penalty = float(time_penalty)
        self._rng = random.Random(self.seed)
        self.stats: dict[str, CandidateStats] = {}
        self.attempts: list[dict[str, Any]] = []
        self._load(state or {})

    # -- persistence --------------------------------------------------------
    def _load(self, state: dict[str, Any]) -> None:
        raw = state.get("candidates") or {}
        for cfg in self.candidates:
            entry = raw.get(cfg.key) or {}
            alpha = float(entry.get("alpha", 0.0) or 0.0)
            beta = float(entry.get("beta", 0.0) or 0.0)
            if alpha <= 0 and beta <= 0:
                alpha, beta, seconds = _prior(cfg, self.host_mb)
            else:
                seconds = float(entry.get("mean_seconds", 0.0) or 0.0)
                if seconds <= 0:
                    seconds = _prior(cfg, self.host_mb)[2]
            self.stats[cfg.key] = CandidateStats(
                alpha=max(0.01, alpha), beta=max(0.01, beta),
                trials=int(entry.get("trials", 0) or 0),
                successes=int(entry.get("successes", 0) or 0),
                mean_seconds=seconds,
                best_grade=float(entry.get("best_grade", 0.0) or 0.0),
                hard_failures=int(entry.get("hard_failures", 0) or 0),
                last=dict(entry.get("last") or {}),
            )
        self.attempts = list(state.get("attempts") or [])[-200:]

    def to_state(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "algorithm": ALGORITHM,
            "seed": self.seed,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "candidates": {k: v.as_dict() for k, v in sorted(self.stats.items())},
            "attempts": self.attempts[-200:],
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        tmp.replace(path)

    # -- scoring ------------------------------------------------------------
    def expected_seconds(self, cfg: BootConfig) -> float:
        s = self.stats[cfg.key].mean_seconds
        return s if s > 0 else _prior(cfg, self.host_mb)[2]

    def _utility(self, cfg: BootConfig) -> float:
        st = self.stats[cfg.key]
        if st.hard_failures >= 2:
            return -1.0
        sampled = self._rng.betavariate(max(0.01, st.alpha), max(0.01, st.beta))
        # Exploration bonus shrinks as the candidate is sampled; it only
        # decides close calls, never overrides a clearly better posterior.
        bonus = self.exploration / math.sqrt(1.0 + st.trials)
        cost = self.time_penalty * min(1.0, self.expected_seconds(cfg) / 600.0)
        return sampled + bonus - cost

    def choose(self) -> BootConfig:
        best, best_score = self.candidates[0], -math.inf
        for cfg in self.candidates:
            score = self._utility(cfg)
            if score > best_score:
                best, best_score = cfg, score
        return best

    def rank(self) -> list[tuple[BootConfig, float, float]]:
        """Deterministic ranking: (candidate, posterior mean, expected seconds)."""
        rows = []
        for cfg in self.candidates:
            st = self.stats[cfg.key]
            rows.append((cfg, st.mean_success, self.expected_seconds(cfg)))
        rows.sort(key=lambda r: (-r[1], r[2]))
        return rows

    # -- learning -----------------------------------------------------------
    def observe(self, outcome: "BootOutcome") -> None:
        cfg = outcome.config
        st = self.stats.setdefault(cfg.key, CandidateStats(
            *_prior(cfg, self.host_mb)))
        grade = max(0.0, min(1.0, float(outcome.grade)))
        st.alpha += grade
        st.beta += 1.0 - grade
        if outcome.hard_failure:
            st.beta += 25.0
            st.hard_failures += 1
        st.trials += 1
        if grade >= 0.85:
            st.successes += 1
        if outcome.elapsed_s > 0:
            # Exponential mean so a slow outlier does not permanently label a
            # configuration as slow after one congested boot.
            st.mean_seconds = (outcome.elapsed_s if st.mean_seconds <= 0
                               else 0.65 * st.mean_seconds + 0.35 * outcome.elapsed_s)
        st.best_grade = max(st.best_grade, grade)
        st.last = {
            "at": outcome.started_at,
            "grade": grade,
            "verified": outcome.verified,
            "visual": outcome.visual,
            "failure": outcome.failure,
            "elapsed_s": round(outcome.elapsed_s, 1),
            "accel": outcome.qemu_accel,
        }
        record = outcome.as_dict()
        record["candidate"] = cfg.key
        record["grade"] = round(grade, 3)
        self.attempts.append(record)

    def summary(self) -> dict[str, Any]:
        total = len(self.attempts)
        successes = sum(1 for a in self.attempts if a.get("grade", 0) >= 0.85)
        return {
            "algorithm": ALGORITHM,
            "seed": self.seed,
            "attempts": total,
            "successes": successes,
            "success_rate": (successes / total) if total else 0.0,
            "best": max((a.get("grade", 0.0) for a in self.attempts), default=0.0),
        }


# ---------------------------------------------------------------------------
# One boot trial
# ---------------------------------------------------------------------------


@dataclass
class BootOutcome:
    config: BootConfig
    started_at: str
    elapsed_s: float
    qemu_accel: str = ""
    verified: bool = False
    visual: bool = False
    timed_out: bool = False
    exited: bool = False
    grade: float = 0.0
    failure: str | None = None
    hard_failure: bool = False
    progress: float = 0.0
    markers: list[str] = field(default_factory=list)
    screenshot: str | None = None
    serial_log: str | None = None
    qemu_log: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config"] = self.config.as_dict()
        d["candidate"] = self.config.key
        return d


def frame_stats(image: Any, sample: int = 6) -> dict[str, Any]:
    """Cheap desktop-likeness metrics from a PIL image / framebuffer."""
    im = image.convert("RGB")
    w, h = im.size
    data = im.tobytes()
    total = 0
    nonblack = 0
    bright = 0
    colors: set[int] = set()
    step = max(1, int(sample)) * 3
    for i in range(0, len(data) - 2, step):
        r, g, b = data[i], data[i + 1], data[i + 2]
        total += 1
        if r > 24 or g > 24 or b > 24:
            nonblack += 1
        if (r + g + b) > 210:
            bright += 1
        colors.add(((r >> 5) << 10) | ((g >> 5) << 5) | (b >> 5))
        if len(colors) > 4096:
            break
    n = max(1, total)
    return {
        "width": int(w), "height": int(h),
        "brightness": round((sum(data[i] + data[i + 1] + data[i + 2]
                                for i in range(0, min(len(data), 30000), 3))
                             / max(1, n * 3.0)), 1),
        "nonblack": round(nonblack / n, 4),
        "bright": round(bright / n, 4),
        "colors": len(colors),
    }


def desktop_like(stats: dict[str, Any]) -> bool:
    return (
        stats.get("width", 0) >= 800
        and stats.get("height", 0) >= 600
        and stats.get("brightness", 0) >= 18
        and stats.get("nonblack", 0) >= 0.10
        and stats.get("bright", 0) >= 0.02
        and stats.get("colors", 0) >= 96
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_log(directory: Path, stem: str, suffix: str, text: str) -> str | None:
    if not text:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.{suffix}.log"
    path.write_text(text, encoding="utf-8", errors="replace")
    return str(path)


def run_trial(cfg: BootConfig, media: Any, qemu: Path, *,
              timeout_s: float = 420.0,
              logs_dir: Path = DEFAULT_LOGS,
              shots_dir: Path = DEFAULT_SCREENSHOTS,
              poll_s: float = 3.0,
              capture: bool = True) -> BootOutcome:
    """Boot one configuration and return measured evidence.

    This is deliberately conservative about declaring success.  A framebuffer
    that merely looks like a desktop is recorded as ``visual``; only a boot
    marker in the guest log sets ``verified``.
    """
    from .poposvm import PopOsError, PopOsVM

    started = _now_iso()
    started_mono = time.monotonic()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{cfg.accel}-{cfg.cpus}c-{cfg.ram_mb}m-{stamp}"
    outcome = BootOutcome(config=cfg, started_at=started, elapsed_s=0.0)
    vm: PopOsVM | None = None
    client = None
    frames: list[dict[str, Any]] = []
    text = ""
    visual_streak = 0
    last_shot: str | None = None
    last_shot_mono = -999.0
    shot_attempts = 0

    try:
        vm = PopOsVM(media, qemu=qemu, ram_mb=cfg.ram_mb, cpus=cfg.cpus,
                     accel=cfg.accel)
        try:
            vm.start()
        except PopOsError as exc:
            outcome.elapsed_s = time.monotonic() - started_mono
            outcome.failure = "qemu-start"
            outcome.hard_failure = True
            outcome.notes.append(str(exc)[:800])
            return outcome

        outcome.qemu_accel = vm.accel
        if vm.accel != cfg.accel:
            outcome.notes.append(
                f"requested {cfg.accel}, QEMU fell back to {vm.accel}")
            outcome.hard_failure = True

        if capture:
            try:
                from .rfb import RFBClient

                client = RFBClient("127.0.0.1", vm.vnc_port, timeout=8.0)
                client.start()
            except Exception as exc:  # pixels are evidence, not a hard gate
                outcome.notes.append(f"VNC capture unavailable: {exc}")
                client = None

        deadline = started_mono + max(30.0, float(timeout_s))
        while time.monotonic() < deadline:
            text = vm.log_tail(24000) + "\n" + vm.serial_tail(48000)
            cls = classify_boot(text, time.monotonic() - started_mono)
            if cls["hard_failure"] and time.monotonic() - started_mono > 8.0:
                outcome.notes.append("hard failure marker in the boot log")
                break
            if not vm.running:
                outcome.exited = True
                break

            now = time.monotonic()
            if client is not None and (shot_attempts < 4 or now - last_shot_mono >= 12.0):
                frame = client.frame()
                if frame is not None:
                    shot_attempts += 1
                    stats = frame_stats(frame)
                    stats["at_s"] = round(now - started_mono, 1)
                    frames.append(stats)
                    last_shot_mono = now
                    if desktop_like(stats):
                        visual_streak += 1
                    else:
                        visual_streak = 0
                    if last_shot is None or visual_streak >= 2:
                        path = shots_dir / f"{stem}-{int(now - started_mono):03d}s.png"
                        try:
                            shots_dir.mkdir(parents=True, exist_ok=True)
                            frame.save(path)
                            last_shot = str(path)
                        except Exception as exc:
                            outcome.notes.append(f"screenshot failed: {exc}")
                    if visual_streak >= 2 and now - started_mono >= 45.0:
                        outcome.notes.append(
                            "framebuffer stayed desktop-like for two samples")
                        break
            time.sleep(max(1.0, float(poll_s)))

        elapsed = time.monotonic() - started_mono
        text = vm.log_tail(48000) + "\n" + vm.serial_tail(96000)
        cls = classify_boot(text, elapsed, visual=visual_streak >= 2,
                            exited=outcome.exited,
                            timed_out=not outcome.exited and elapsed >= timeout_s)
        outcome.elapsed_s = elapsed
        outcome.verified = bool(cls["verified"])
        outcome.visual = bool(cls["visual"])
        outcome.failure = cls["failure"]
        outcome.hard_failure = bool(cls["hard_failure"]) or outcome.hard_failure
        outcome.progress = float(cls["progress"])
        outcome.grade = float(cls["grade"])
        outcome.markers = list(cls["markers"])
        outcome.timed_out = bool(not outcome.verified and not outcome.visual
                                 and not outcome.exited and elapsed >= timeout_s)
        if last_shot is None and client is not None:
            frame = client.frame()
            if frame is not None:
                path = shots_dir / f"{stem}-final.png"
                try:
                    shots_dir.mkdir(parents=True, exist_ok=True)
                    frame.save(path)
                    last_shot = str(path)
                except Exception:
                    pass
        outcome.screenshot = last_shot
        if frames:
            best = max(frames, key=lambda s: (s.get("colors", 0)
                                              * s.get("nonblack", 0)))
            outcome.notes.append(
                "best frame: "
                f"{best['width']}x{best['height']} colors={best['colors']} "
                f"nonblack={best['nonblack']} brightness={best['brightness']}")
        if outcome.verified:
            outcome.notes.append("verified by a guest boot marker")
        elif outcome.visual:
            outcome.notes.append(
                "visual-only success: framebuffer is desktop-like, but no "
                "guest boot marker was captured")
        return outcome
    finally:
        if vm is not None:
            # Copy the evidence out before PopOsVM.stop() removes its workdir.
            qemu_text = vm.log_tail(96000)
            serial_text = vm.serial_tail(192000)
            outcome.qemu_log = _write_log(logs_dir, stem, "qemu", qemu_text)
            outcome.serial_log = _write_log(logs_dir, stem, "serial", serial_text)
            if not outcome.elapsed_s:
                outcome.elapsed_s = time.monotonic() - started_mono
            try:
                vm.stop()
            except Exception:
                pass
        if client is not None:
            try:
                client.stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Orchestration used by the CLI
# ---------------------------------------------------------------------------

_BOOT_STATUS = {
    0: "success",
    1: "no boot",
    2: "no boot",
}


def success(outcome: BootOutcome) -> bool:
    return bool(outcome.verified or outcome.visual)


def run_boot(args: Any) -> int:
    """Implementation of ``gt boot``.  Returns a process exit code."""
    from .poposvm import (PopOsError, find_media, find_qemu, install_qemu,
                          qemu_supports)

    state_path = Path(getattr(args, "state", None) or DEFAULT_STATE)
    logs_dir = Path(getattr(args, "logs", None) or DEFAULT_LOGS)
    shots_dir = Path(getattr(args, "screenshots", None) or DEFAULT_SCREENSHOTS)
    report_path = Path(getattr(args, "report", None)
                       or (ROOT / "reports" / "boot_report.json"))

    if getattr(args, "reset", False) and state_path.is_file():
        state_path.unlink()

    qemu = Path(args.qemu) if getattr(args, "qemu", None) else find_qemu()
    if qemu is None and getattr(args, "install_qemu", False):
        qemu = install_qemu(progress=print)
    if qemu is None:
        raise PopOsError(
            "qemu-system-x86_64 was not found. Run `gt qemu-install` once "
            "(or set GT_QEMU), then re-run `gt boot`.")

    # An explicit --media wins; otherwise the verified read-only capture of
    # the physical stick is preferred when present, then any Pop!_OS ISO.
    media_arg = getattr(args, "media", None)
    usb_arg = getattr(args, "usb_image", None)
    iso_arg = getattr(args, "iso", None)
    if media_arg:
        path = Path(media_arg).expanduser()
        if not path.is_file():
            raise PopOsError(f"media not found: {path}")
        usb_arg, iso_arg = (str(path), None) if path.suffix.lower() != ".iso" else (None, str(path))
    elif not usb_arg and not iso_arg and DEFAULT_CAPTURE.is_file():
        usb_arg = str(DEFAULT_CAPTURE)
    media = find_media(iso_arg, usb_arg)

    accels = []
    requested = getattr(args, "accel", "auto") or "auto"
    if requested in ("auto", "whpx") and os.name == "nt" and qemu_supports(qemu, "whpx"):
        accels.append("whpx")
    if requested in ("auto", "tcg", "whpx"):
        accels.append("tcg")
    if not accels:
        accels = ["tcg"]

    host_mb = host_memory_mb()
    cpus = getattr(args, "cpus", None)
    cpu_opts = ([int(x) for x in str(cpus).split(",") if x.strip()]
                if isinstance(cpus, str) else
                (list(cpus) if cpus else default_cpu_options()))
    rams = getattr(args, "rams", None)
    ram_opts = ([int(x) for x in str(rams).split(",") if x.strip()]
                if rams else default_ram_options(host_mb))
    candidates = candidate_grid(accels, cpu_opts, ram_opts)

    state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
    search = AdaptiveBootSearch(candidates, state=state,
                                seed=int(getattr(args, "seed", 20261124)),
                                host_mb=host_mb)

    print(f"[gt] media: {media.description}")
    print(f"[gt] media path: {media.path}")
    print(f"[gt] qemu: {qemu}")
    print(f"[gt] host RAM: {host_mb or '?'} MiB, logical CPUs: {os.cpu_count()}")
    print(f"[gt] policy: {ALGORITHM} (state {state_path})")
    print("[gt] ranked candidates (posterior mean success, expected seconds):")
    for cfg, p, secs in search.rank():
        print(f"       {cfg.key:22s} p={p:.3f}  ~{secs:.0f}s")

    if getattr(args, "dry_run", False):
        print("[gt] dry run: no guest started")
        return 0

    trials = max(1, int(getattr(args, "trials", 1) or 1))
    timeout_s = max(45.0, float(getattr(args, "timeout", 420) or 420))
    keep_going = bool(getattr(args, "keep_going", False))
    any_success = False
    outcomes: list[BootOutcome] = []

    for i in range(trials):
        cfg = search.choose()
        print(f"\n[gt] trial {i + 1}/{trials}: {cfg.key} "
              f"(timeout {timeout_s:.0f}s)")
        outcome = run_trial(cfg, media, qemu, timeout_s=timeout_s,
                            logs_dir=logs_dir, shots_dir=shots_dir,
                            capture=not getattr(args, "no_screenshot", False))
        outcomes.append(outcome)
        search.observe(outcome)
        search.save(state_path)
        status = ("VERIFIED" if outcome.verified else
                  "VISUAL" if outcome.visual else
                  "FAILED")
        print(f"[gt] {status} in {outcome.elapsed_s:.0f}s "
              f"accel={outcome.qemu_accel or '?'} grade={outcome.grade:.2f} "
              f"failure={outcome.failure or '-'}")
        if outcome.screenshot:
            print(f"[gt] screenshot: {outcome.screenshot}")
        if outcome.serial_log:
            print(f"[gt] guest log: {outcome.serial_log}")
        if outcome.notes:
            for note in outcome.notes[-4:]:
                print(f"       {note}")
        if success(outcome):
            any_success = True
            if not keep_going:
                break

    report = {
        "generated": _now_iso(),
        "algorithm": ALGORITHM,
        "media": {
            "path": str(media.path), "kind": media.kind,
            "label": media.label, "size": media.size,
        },
        "host": {"ram_mb": host_mb, "logical_cpus": os.cpu_count()},
        "policy": search.summary(),
        "outcomes": [o.as_dict() for o in outcomes],
        "state": str(state_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[gt] report: {report_path}")
    print(f"[gt] policy state: {state_path}")
    print(f"[gt] boot {'succeeded' if any_success else 'did not succeed'} "
          f"in {len(outcomes)} trial(s)")
    return 0 if any_success else 2
