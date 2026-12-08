#!/usr/bin/env python3
"""Persistently pause/resume Twins inference: exo-twins off|on|status.

Uses the operator's SSH configuration. No sudo, server credentials, model
configuration changes or Studio/Spark actions. Off cancels active inference.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict, cast

EXO = "com.teamwcv.exo.bigbrain"
GUARD = "com.teamwcv.exo.reconnect"
GATE = "com.teamwcv.exo.dock-gate"
WATCHER = "com.teamwcv.laguna-fallback.watcher"
FALLBACK = "com.teamwcv.laguna-fallback.server"
# Stop controllers before their children; persistent disable precedes all stops.
STOP_ORDER = (GATE, WATCHER, GUARD, FALLBACK, EXO)
HOSTS = ("smbpt", "smbp")
# A Twin that is also a CI/build host keeps a sleep assertion while inference is
# off: EXO's caffeinate was the only thing keeping it awake, so without it the
# lid-closed Mac sleeps every few minutes and drops off the tailnet and out of CI
# dispatch. Present only where its plist is installed (wc-smbpt, from Tooling);
# kept apart from STOP_ORDER so the pause record and its exact restore are
# unchanged.
KEEPAWAKE = "com.teamwcv.ci-host.keepawake"


class JobStatus(TypedDict):
    disabled: bool
    loaded: bool


class SavedState(TypedDict):
    mode: str
    previous: dict[str, JobStatus]


class BaseStatus(TypedDict):
    host: str
    mode: str
    jobs: dict[str, JobStatus]


class Status(BaseStatus, total=False):
    ci_host_keepawake: JobStatus
    dry_run: bool
    requested: str
    stop_order: list[str]
    note: str


class Arguments(argparse.Namespace):
    action: str = "status"
    dry_run: bool = False
    local: bool = False


def read_state(path: Path) -> SavedState | None:
    if not path.exists():
        return None
    raw = cast(object, json.loads(path.read_text()))
    if not isinstance(raw, dict):
        raise TypeError("Twins pause record must be an object")
    data = cast(dict[str, object], raw)
    mode, previous = data.get("mode"), data.get("previous")
    if mode not in ("off", "disabling", "resuming") or not isinstance(previous, dict):
        raise ValueError("Invalid Twins pause record; refusing to change launchd")
    jobs: dict[str, JobStatus] = {}
    for label, value in cast(dict[object, object], previous).items():
        if (
            not isinstance(label, str)
            or label not in STOP_ORDER
            or not isinstance(value, dict)
        ):
            raise ValueError("Unrecognized job in Twins pause record")
        job = cast(dict[str, object], value)
        disabled, loaded = job.get("disabled"), job.get("loaded")
        if not isinstance(disabled, bool) or not isinstance(loaded, bool):
            raise TypeError("Invalid job state in Twins pause record")
        jobs[label] = {"disabled": disabled, "loaded": loaded}
    return {"mode": str(mode), "previous": jobs}


class Launchd:
    def __init__(self) -> None:
        self.domain = f"gui/{os.getuid()}"

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/launchctl", *args],
            capture_output=True,
            text=True,
            check=check,
            timeout=180,
        )

    def loaded(self, label: str) -> bool:
        result = self.run("print", f"{self.domain}/{label}", check=False)
        if result.returncode and "Could not find service" not in result.stderr:
            raise RuntimeError(f"Cannot inspect {label}: {result.stderr.strip()}")
        return result.returncode == 0

    def disabled(self) -> dict[str, bool]:
        output = self.run("print-disabled", self.domain).stdout
        if "disabled services" not in output:
            raise RuntimeError(
                "launchctl print-disabled returned an unrecognized format"
            )
        return {
            match.group(1): match.group(2) in ("true", "disabled")
            for match in re.finditer(
                r'"([^"]+)"\s*=>\s*(true|false|enabled|disabled)', output
            )
        }

    def set_disabled(self, label: str, disabled: bool) -> None:
        self.run("disable" if disabled else "enable", f"{self.domain}/{label}")

    def stop(self, label: str) -> None:
        if self.loaded(label):
            self.run("bootout", f"{self.domain}/{label}")
            # bootout can return while launchd still reports the terminating
            # job. Wait for removal before checking the final paused state.
            deadline = time.monotonic() + 30
            while self.loaded(label):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"{label} is still loaded 30 seconds after bootout; "
                        "automatic startup stays disabled; inspect status and retry off"
                    )
                time.sleep(0.25)

    def start(self, label: str, plist: Path) -> None:
        if not self.loaded(label):
            self.run("bootstrap", self.domain, str(plist))


def job_paths(home: Path) -> dict[str, Path]:
    paths = {
        label: home / "Library/LaunchAgents" / f"{label}.plist" for label in STOP_ORDER
    }
    paths[FALLBACK] = (
        home
        / ".orchestraitor/deployments/laguna-fallback-20261117"
        / f"{FALLBACK}.plist"
    )
    return {label: path for label, path in paths.items() if path.is_file()}


def keepawake_path(home: Path) -> Path | None:
    path = home / "Library/LaunchAgents" / f"{KEEPAWAKE}.plist"
    return path if path.is_file() else None


def save(path: Path, value: SavedState) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def snapshot(
    manager: Launchd,
    jobs: dict[str, Path],
    state: SavedState | None,
    keepawake: Path | None = None,
) -> Status:
    disabled = manager.disabled()
    status: Status = {
        "host": socket.gethostname(),
        "mode": state["mode"] if state else "automatic",
        "jobs": {
            label: {
                "disabled": disabled.get(label, False),
                "loaded": manager.loaded(label),
            }
            for label in jobs
        },
    }
    if keepawake:
        status["ci_host_keepawake"] = {
            "disabled": disabled.get(KEEPAWAKE, False),
            "loaded": manager.loaded(KEEPAWAKE),
        }
    return status


def keepawake_loaded(status: Status) -> bool:
    job = status.get("ci_host_keepawake")
    return bool(job and job["loaded"])


def hold_awake(manager: Launchd, keepawake: Path) -> None:
    manager.set_disabled(KEEPAWAKE, False)
    manager.start(KEEPAWAKE, keepawake)


def release_awake(manager: Launchd) -> None:
    # Disabled as well as stopped, so a reboot while inference runs does not
    # leave a second, operator-invisible sleep assertion behind.
    manager.set_disabled(KEEPAWAKE, True)
    manager.stop(KEEPAWAKE)


def control(action: str, manager: Launchd, home: Path, dry_run: bool = False) -> Status:
    jobs = job_paths(home)
    if EXO not in jobs:
        raise RuntimeError(
            "Twins EXO launch agent is missing; refusing to change this host"
        )
    state_path = home / ".config/exo/twins-control.json"
    state: SavedState | None = read_state(state_path)
    keepawake = keepawake_path(home)
    before = snapshot(manager, jobs, state, keepawake)
    if action == "status":
        return before
    if dry_run:
        planned: Status = {
            **before,
            "dry_run": True,
            "requested": action,
            "stop_order": [label for label in STOP_ORDER if label in jobs],
        }
        if keepawake:
            planned["note"] = (
                f"off keeps {KEEPAWAKE} running; on releases it once EXO is back"
            )
        return planned

    if action == "off":
        if not state:
            # Save the original policy before the first mutation. Retries must
            # not overwrite it with a partially disabled configuration.
            state = {"mode": "disabling", "previous": before["jobs"]}
            save(state_path, state)
        # Hold the host awake before EXO's caffeinate goes, so CI never sees a gap.
        if keepawake:
            hold_awake(manager, keepawake)
        for label in jobs:
            manager.set_disabled(label, True)
        for label in STOP_ORDER:
            if label in jobs:
                manager.stop(label)
        after = snapshot(manager, jobs, state, keepawake)
        if any(not job["disabled"] or job["loaded"] for job in after["jobs"].values()):
            raise RuntimeError("Twins shutdown incomplete; run status, then retry off")
        if keepawake and not keepawake_loaded(after):
            raise RuntimeError(
                f"{KEEPAWAKE} did not load; this CI host may sleep. Run status, then retry off"
            )
        state["mode"] = "off"
        save(state_path, state)
        return {**after, "mode": "off"}

    if not state:
        if keepawake and keepawake_loaded(before) and before["jobs"][EXO]["loaded"]:
            # EXO already holds the host awake; drop a keep-awake left from an
            # interrupted on so only one switch owns the assertion.
            release_awake(manager)
            before = snapshot(manager, jobs, state, keepawake)
        return {
            **before,
            "note": "No operator pause to undo; existing automatic policy retained",
        }
    previous = state["previous"]
    if set(previous) != set(jobs):
        raise RuntimeError(
            "Twins job inventory changed while paused; inspect before resuming"
        )
    state["mode"] = "resuming"
    save(state_path, state)
    # Restore the exact pre-pause enablement, including maintenance disables.
    for label, job in previous.items():
        manager.set_disabled(label, job["disabled"])
    gate_resumes = (
        GATE in previous and previous[GATE]["loaded"] and not previous[GATE]["disabled"]
    )
    watcher_resumes = (
        WATCHER in previous
        and previous[WATCHER]["loaded"]
        and not previous[WATCHER]["disabled"]
    )
    started: list[str] = []
    for label in (EXO, GUARD, GATE, WATCHER, FALLBACK):
        if label not in previous:
            continue
        job = previous[label]
        if job["disabled"] or not job["loaded"]:
            continue
        # Let the existing dock/power and fallback rules decide which engine
        # should start now, rather than resurrecting a stale loaded snapshot.
        if gate_resumes and label in (EXO, GUARD):
            continue
        if watcher_resumes and label == FALLBACK:
            continue
        manager.start(label, jobs[label])
        started.append(label)
    after = snapshot(manager, jobs, state, keepawake)
    if any(
        after["jobs"][label]["disabled"] != job["disabled"]
        for label, job in previous.items()
    ) or any(not after["jobs"][label]["loaded"] for label in started):
        raise RuntimeError("Twins resume incomplete; pause record retained for retry")
    # Hand the host back to EXO's own caffeinate only once EXO is loaded; if the
    # restored policy leaves EXO off, the CI host stays awake on its own.
    if keepawake and after["jobs"][EXO]["loaded"]:
        release_awake(manager)
        after = snapshot(manager, jobs, state, keepawake)
    state_path.unlink()
    return {
        **after,
        "mode": "automatic",
        "note": "Previous policy restored; dock/fallback gates may take up to two minutes",
    }


def local(action: str, dry_run: bool) -> Status:
    host = socket.gethostname().split(".")[0].lower()
    if host not in ("wc-smbp", "wc-smbpt"):
        raise RuntimeError(
            f"Expected wc-smbp or wc-smbpt, got {host}; refusing local operation"
        )
    home = Path.home()
    if action == "status" or dry_run:
        return control(action, Launchd(), home, dry_run)
    directory = home / ".config/exo"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "twins-control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return control(action, Launchd(), home)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("status", "off", "on"), nargs="?", default="status"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect only; do not stop or disable anything",
    )
    parser.add_argument("--local", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(namespace=Arguments())
    if args.local:
        print(json.dumps(local(args.action, args.dry_run), indent=2))
        return 0
    source = Path(__file__).read_text()
    failed = False
    # SMBPT first prevents its fallback watcher loading Laguna when SMBP exits.
    for host in HOSTS:
        command = "/usr/bin/python3 - --local " + args.action
        if args.dry_run:
            command += " --dry-run"
        try:
            result = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    # The operator aliases use .local; mDNS resolution can outlast
                    # ConnectTimeout when a Twin sleeps after caffeinate exits.
                    "-o",
                    f"Hostname=wc-{host}.taile43e67.ts.net",
                    "-o",
                    "ServerAliveInterval=5",
                    "-o",
                    "ServerAliveCountMax=2",
                    host,
                    command,
                ],
                input=source,
                text=True,
                capture_output=True,
                timeout=420,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            failed = True
            print(
                f"{host}: SSH operation failed: {error}; continuing to next Twin",
                file=sys.stderr,
            )
            continue
        print(f"{host}:\n{result.stdout or result.stderr}", flush=True)
        if result.returncode:
            failed = True
            print(
                f"{host}: operation failed; no all-Twins success claimed. Retry when reachable.",
                file=sys.stderr,
            )
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Twins control failed: {error}", file=sys.stderr)
        sys.exit(1)
