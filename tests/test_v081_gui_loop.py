"""v0.8.1: an exception in a Tk tick must not silently kill the loop."""

import unittest
from types import SimpleNamespace

try:
    import god_mode.interface as interface
except ImportError:  # tkinter missing; the older GUI smoke test reports that
    interface = None


class FakeRoot:
    def __init__(self):
        self.scheduled = []

    def after(self, delay, callback):
        self.scheduled.append((delay, callback))


def make_stub(fail_times):
    calls = {"advance": 0}

    def advance(_n):
        calls["advance"] += 1
        if calls["advance"] <= fail_times:
            raise RuntimeError("boom %d" % calls["advance"])
        return 1

    stub = SimpleNamespace(
        is_running=True,
        loop_errors=0,
        status_message="",
        tick_delay=5,
        root=FakeRoot(),
        mode="v2",
        ticks_per_frame=1,
        speed=SimpleNamespace(get=lambda: 3),
        _advance=advance,
        update_canvas=lambda: None,
        update_stats=lambda: None,
    )
    stub.loop_simulation = lambda: None
    return stub, calls


@unittest.skipIf(interface is None, "tkinter is not installed")
class GuiLoopTests(unittest.TestCase):
    def run_loop(self, stub):
        interface.ArtimGUI.loop_simulation(stub)

    def test_error_is_reported_and_loop_keeps_rescheduling(self):
        stub, _ = make_stub(fail_times=1)
        with self.assertLogs(interface.LOGGER, level="ERROR"):
            self.run_loop(stub)
        self.assertTrue(stub.is_running)
        self.assertIn("boom 1", stub.status_message)
        self.assertEqual(len(stub.root.scheduled), 1)

    def test_loop_recovers_after_a_transient_error(self):
        stub, _ = make_stub(fail_times=1)
        with self.assertLogs(interface.LOGGER, level="ERROR"):
            self.run_loop(stub)
        self.run_loop(stub)
        self.assertEqual(stub.loop_errors, 0)
        self.assertEqual(stub.status_message, "")
        self.assertTrue(stub.is_running)

    def test_repeated_errors_pause_cleanly(self):
        stub, _ = make_stub(fail_times=10**6)
        with self.assertLogs(interface.LOGGER, level="ERROR"):
            for _ in range(interface.MAX_CONSECUTIVE_LOOP_ERRORS):
                self.run_loop(stub)
        self.assertFalse(stub.is_running)
        self.assertIn("متوقف شد", stub.status_message)
        self.assertEqual(len(stub.root.scheduled), interface.MAX_CONSECUTIVE_LOOP_ERRORS - 1)

    def test_a_stopped_loop_does_nothing(self):
        stub, calls = make_stub(fail_times=0)
        stub.is_running = False
        self.run_loop(stub)
        self.assertEqual(calls["advance"], 0)
        self.assertEqual(stub.root.scheduled, [])


if __name__ == "__main__":
    unittest.main()
