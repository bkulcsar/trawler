"""Resource use of the service and of the computer, from /proc on Linux (the Pi). No extra package.
On other systems the optional psutil package is used if it is installed; else the values are None."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

_last_cpu: tuple[float, float] | None = None   # (process CPU seconds, wall time) of the last call


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _proc_status() -> dict:
    out = {}
    for line in _read("/proc/self/status").splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM", "Threads"):
            out[k] = v.strip()
    return out


def _kb(v: str | None) -> float | None:
    try:
        return round(int(v.split()[0]) / 1024, 1) if v else None
    except (ValueError, IndexError):
        return None


def snapshot(data_dir: Path | None = None) -> dict:
    """Memory (MB), CPU (% of one core since the last call), load, temperature, disk."""
    global _last_cpu
    info: dict = {"pid": os.getpid(), "cpu_count": os.cpu_count()}
    cpu_s = time.process_time()
    wall = time.monotonic()
    if _last_cpu is not None and wall > _last_cpu[1]:
        info["process_cpu_percent"] = round(100 * (cpu_s - _last_cpu[0]) / (wall - _last_cpu[1]), 1)
    _last_cpu = (cpu_s, wall)
    st = _proc_status()
    if st:
        info["process_rss_mb"] = _kb(st.get("VmRSS"))
        info["process_peak_mb"] = _kb(st.get("VmHWM"))
        info["threads"] = int(st.get("Threads", "0") or 0)
        mem = {}
        for line in _read("/proc/meminfo").splitlines():
            k, _, v = line.partition(":")
            mem[k] = v.strip()
        info["system_total_mb"] = _kb(mem.get("MemTotal"))
        info["system_available_mb"] = _kb(mem.get("MemAvailable"))
        load = _read("/proc/loadavg").split()
        if load:
            info["load_1m"], info["load_5m"], info["load_15m"] = (float(x) for x in load[:3])
        temp = _read("/sys/class/thermal/thermal_zone0/temp").strip()
        if temp.isdigit():
            info["cpu_temp_c"] = round(int(temp) / 1000, 1)
        up = _read("/proc/uptime").split()
        if up:
            info["system_uptime_h"] = round(float(up[0]) / 3600, 1)
    else:
        try:
            import psutil
            p = psutil.Process()
            m = p.memory_info()
            info["process_rss_mb"] = round(m.rss / 2 ** 20, 1)
            info["process_peak_mb"] = round(getattr(m, "peak_wset", m.rss) / 2 ** 20, 1)
            info["threads"] = p.num_threads()
            vm = psutil.virtual_memory()
            info["system_total_mb"] = round(vm.total / 2 ** 20, 1)
            info["system_available_mb"] = round(vm.available / 2 ** 20, 1)
        except Exception:   # psutil is optional
            pass
    if data_dir is not None and Path(data_dir).exists():
        du = shutil.disk_usage(data_dir)
        info["disk_free_gb"] = round(du.free / 2 ** 30, 1)
        info["disk_total_gb"] = round(du.total / 2 ** 30, 1)
    return info


def folder_size_mb(path: Path) -> float:
    total = 0
    if Path(path).exists():
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return round(total / 2 ** 20, 1)
