"""Exercise persistent operator intent without stopping real inference."""

import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "twins_control", Path(__file__).with_name("twins_control.py")
)
assert spec is not None and spec.loader is not None
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)


class FakeLaunchd:
    def __init__(self, labels):
        self.flags = dict.fromkeys(labels, False)
        self.running = set(labels) - {tc.FALLBACK}
        self.events = []
        self.fail_stop = None

    def disabled(self):
        return self.flags.copy()

    def loaded(self, label):
        return label in self.running

    def set_disabled(self, label, disabled):
        self.events.append(("disable" if disabled else "enable", label))
        self.flags[label] = disabled

    def stop(self, label):
        if label == self.fail_stop:
            raise RuntimeError("injected stop failure")
        self.events.append(("stop", label))
        self.running.discard(label)

    def start(self, label, _plist):
        if self.flags[label]:
            raise RuntimeError("disabled jobs cannot start")
        self.events.append(("start", label))
        self.running.add(label)


class TwinsControlTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        agents = self.home / "Library/LaunchAgents"
        agents.mkdir(parents=True)
        for label in tc.STOP_ORDER:
            if label != tc.FALLBACK:
                (agents / f"{label}.plist").touch()
        fallback = self.home / ".orchestraitor/deployments/laguna-fallback-20261117"
        fallback.mkdir(parents=True)
        (fallback / f"{tc.FALLBACK}.plist").touch()
        (self.home / ".config/exo").mkdir(parents=True)
        self.state = self.home / ".config/exo/twins-control.json"
        self.manager = FakeLaunchd(tc.STOP_ORDER)

    def run_action(self, action, dry_run=False):
        return tc.control(action, self.manager, self.home, dry_run)

    def test_off_disables_every_job_before_stopping_controllers_then_workers(self):
        result = self.run_action("off")
        self.assertEqual(result["mode"], "off")
        self.assertTrue(all(self.manager.flags.values()))
        self.assertFalse(self.manager.running)
        self.assertEqual(
            [event[0] for event in self.manager.events[:5]], ["disable"] * 5
        )
        self.assertEqual(
            self.manager.events[5:], [("stop", job) for job in tc.STOP_ORDER]
        )

    def test_repeated_off_preserves_policy_and_on_defers_to_gates(self):
        self.manager.flags[tc.GUARD] = True
        self.manager.running.remove(tc.GUARD)
        self.run_action("off")
        original = json.loads(self.state.read_text())["previous"]
        self.run_action("off")
        self.assertEqual(json.loads(self.state.read_text())["previous"], original)
        self.manager.events.clear()
        self.run_action("on")
        self.assertTrue(self.manager.flags[tc.GUARD])
        self.assertEqual(self.manager.running, {tc.GATE, tc.WATCHER})
        self.assertFalse(self.state.exists())

    def test_smbpt_without_dock_gate_resumes_exo_and_guard(self):
        (self.home / f"Library/LaunchAgents/{tc.GATE}.plist").unlink()
        self.run_action("off")
        self.run_action("on")
        self.assertTrue({tc.EXO, tc.GUARD, tc.WATCHER} <= self.manager.running)
        self.assertNotIn(tc.FALLBACK, self.manager.running)

    def test_partial_failure_keeps_original_state_for_retry(self):
        self.manager.fail_stop = tc.EXO
        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.run_action("off")
        self.assertTrue(all(self.manager.flags.values()))
        original = json.loads(self.state.read_text())["previous"]
        self.manager.fail_stop = None
        self.run_action("off")
        self.assertEqual(json.loads(self.state.read_text())["previous"], original)
        self.assertEqual(self.run_action("status")["mode"], "off")

    def test_status_and_dry_run_never_write_or_mutate(self):
        self.run_action("status")
        self.run_action("off", dry_run=True)
        self.run_action("on", dry_run=True)
        self.assertFalse(self.state.exists())
        self.assertEqual(self.manager.events, [])

    def test_on_without_pause_preserves_existing_setup(self):
        self.run_action("on")
        self.assertEqual(self.manager.events, [])

    def test_changed_inventory_refuses_resume(self):
        self.run_action("off")
        (self.home / f"Library/LaunchAgents/{tc.GATE}.plist").unlink()
        with self.assertRaisesRegex(RuntimeError, "inventory changed"):
            self.run_action("on")
        self.assertTrue(self.state.exists())
        self.assertFalse(self.manager.running)

    def test_malformed_state_refuses_mutation(self):
        self.state.write_text('{"mode":"off","previous":{"unexpected":{}}}')
        with self.assertRaisesRegex(ValueError, "Unrecognized job"):
            self.run_action("on")
        self.assertEqual(self.manager.events, [])


class RemoteControlTests(unittest.TestCase):
    def test_ssh_timeout_still_processes_other_twin(self):
        for action in ("off", "on", "status"):
            with (
                self.subTest(action=action),
                patch.object(tc.sys, "argv", ["exo-twins", action]),
                patch.object(tc.sys, "stdout", io.StringIO()),
                patch.object(tc.sys, "stderr", io.StringIO()),
                patch.object(
                    tc.subprocess,
                    "run",
                    side_effect=[
                        subprocess.TimeoutExpired("ssh", 420),
                        subprocess.CompletedProcess("ssh", 0, stdout="ok", stderr=""),
                    ],
                ) as run,
            ):
                self.assertEqual(tc.main(), 1)
                self.assertEqual(run.call_count, 2)
                self.assertEqual(run.call_args_list[1].args[0][-2], "smbp")

    def test_ssh_launch_error_still_processes_other_twin(self):
        with (
            patch.object(tc.sys, "argv", ["exo-twins", "status"]),
            patch.object(tc.sys, "stdout", io.StringIO()),
            patch.object(tc.sys, "stderr", io.StringIO()),
            patch.object(
                tc.subprocess,
                "run",
                side_effect=[
                    OSError("SSH unavailable"),
                    subprocess.CompletedProcess("ssh", 0, stdout="ok", stderr=""),
                ],
            ) as run,
        ):
            self.assertEqual(tc.main(), 1)
            self.assertEqual(run.call_count, 2)


class LaunchdStopTests(unittest.TestCase):
    def test_bootout_waits_for_delayed_job_removal(self):
        manager = tc.Launchd()
        with (
            patch.object(
                manager, "loaded", side_effect=[True, True, True, False]
            ) as loaded,
            patch.object(manager, "run") as run,
            patch.object(tc.time, "sleep") as sleep,
        ):
            manager.stop(tc.EXO)
        run.assert_called_once_with("bootout", f"{manager.domain}/{tc.EXO}")
        self.assertEqual(loaded.call_count, 4)
        self.assertEqual(sleep.call_count, 2)

    def test_stuck_job_reports_failure_after_bounded_wait(self):
        manager = tc.Launchd()
        with (
            patch.object(manager, "loaded", return_value=True),
            patch.object(manager, "run"),
            patch.object(tc.time, "monotonic", side_effect=[100, 131]),
            self.assertRaisesRegex(RuntimeError, "still loaded 30 seconds"),
        ):
            manager.stop(tc.EXO)

    def test_already_stopped_job_is_not_booted_out_again(self):
        manager = tc.Launchd()
        with (
            patch.object(manager, "loaded", return_value=False),
            patch.object(manager, "run") as run,
        ):
            manager.stop(tc.EXO)
        run.assert_not_called()


class CiHostKeepAwakeTests(unittest.TestCase):
    """wc-smbpt is also a CI host: off must leave it awake, on hands back to EXO."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        agents = self.home / "Library/LaunchAgents"
        agents.mkdir(parents=True)
        # wc-smbpt's real set: no dock gate (that is wc-smbp's), Laguna fallback deployed.
        labels = [label for label in tc.STOP_ORDER if label != tc.GATE]
        for label in labels:
            if label != tc.FALLBACK:
                (agents / f"{label}.plist").touch()
        fallback = self.home / ".orchestraitor/deployments/laguna-fallback-20261117"
        fallback.mkdir(parents=True)
        (fallback / f"{tc.FALLBACK}.plist").touch()
        (agents / f"{tc.KEEPAWAKE}.plist").touch()
        (self.home / ".config/exo").mkdir(parents=True)
        self.manager = FakeLaunchd([*labels, tc.KEEPAWAKE])
        # Installed but parked while EXO's caffeinate holds the host.
        self.manager.flags[tc.KEEPAWAKE] = True
        self.manager.running.discard(tc.KEEPAWAKE)

    def test_off_holds_the_host_awake_before_any_exo_job_stops(self):
        result = tc.control("off", self.manager, self.home)
        self.assertEqual(result["mode"], "off")
        self.assertEqual(
            result["ci_host_keepawake"], {"disabled": False, "loaded": True}
        )
        start = self.manager.events.index(("start", tc.KEEPAWAKE))
        first_stop = next(
            i for i, event in enumerate(self.manager.events) if event[0] == "stop"
        )
        self.assertLess(start, first_stop)
        self.assertNotIn(
            tc.KEEPAWAKE,
            json.loads((self.home / ".config/exo/twins-control.json").read_text())[
                "previous"
            ],
        )

    def test_on_releases_the_keepawake_only_after_exo_is_loaded(self):
        tc.control("off", self.manager, self.home)
        self.manager.events.clear()
        result = tc.control("on", self.manager, self.home)
        self.assertEqual(result["mode"], "automatic")
        self.assertEqual(
            result["ci_host_keepawake"], {"disabled": True, "loaded": False}
        )
        self.assertLess(
            self.manager.events.index(("start", tc.EXO)),
            self.manager.events.index(("stop", tc.KEEPAWAKE)),
        )

    def test_on_keeps_the_host_awake_when_the_restored_policy_leaves_exo_off(self):
        self.manager.flags[tc.EXO] = True
        self.manager.running.discard(tc.EXO)
        tc.control("off", self.manager, self.home)
        result = tc.control("on", self.manager, self.home)
        self.assertFalse(result["jobs"][tc.EXO]["loaded"])
        self.assertTrue(result["ci_host_keepawake"]["loaded"])

    def test_status_and_dry_run_report_the_keepawake_without_changing_it(self):
        status = tc.control("status", self.manager, self.home)
        self.assertEqual(
            status["ci_host_keepawake"], {"disabled": True, "loaded": False}
        )
        dry = tc.control("off", self.manager, self.home, dry_run=True)
        self.assertIn(tc.KEEPAWAKE, dry["note"])
        self.assertEqual(self.manager.events, [])

    def test_on_keeps_the_host_awake_while_a_dock_gate_still_decides_on_exo(self):
        (self.home / "Library/LaunchAgents" / f"{tc.GATE}.plist").touch()
        self.manager.flags[tc.GATE] = False
        self.manager.running.add(tc.GATE)
        tc.control("off", self.manager, self.home)
        result = tc.control("on", self.manager, self.home)
        self.assertFalse(result["jobs"][tc.EXO]["loaded"])
        self.assertTrue(result["ci_host_keepawake"]["loaded"])
        # Once the gate has loaded EXO, the next on (no pause to undo) hands back.
        self.manager.running.add(tc.EXO)
        settled = tc.control("on", self.manager, self.home)
        self.assertEqual(
            settled["ci_host_keepawake"], {"disabled": True, "loaded": False}
        )

    def test_a_twin_without_the_keepawake_plist_is_unchanged(self):
        (self.home / "Library/LaunchAgents" / f"{tc.KEEPAWAKE}.plist").unlink()
        result = tc.control("off", self.manager, self.home)
        self.assertNotIn("ci_host_keepawake", result)
        self.assertNotIn(("start", tc.KEEPAWAKE), self.manager.events)


if __name__ == "__main__":
    unittest.main()
