import unittest

from cognition.compatibility import (
    IncompatibleArchitectures,
    check_compatibility,
)
from cognition.contract import Action, CognitiveArchitecture, Limits
from cognition.graph import GraphArchitecture
from cognition.declarative import ReflexArchitecture, RuleTableArchitecture
from tests.helpers import SilentArchitecture


class SonarArchitecture(CognitiveArchitecture):
    arch_type = "test_sonar"

    def observe(self, sensors):
        pass

    def decide(self):
        return Action.idle()

    def io_profile(self):
        return {
            "arch_type": self.arch_type,
            "sensors": ["sonar"],
            "channels": ["move_x"],
            "required_sensors": ["sonar"],
        }

    def to_dict(self):
        return {"arch_type": self.arch_type}

    @classmethod
    def from_dict(cls, data, limits=None):
        return cls(limits=limits)


class CompatibilityTests(unittest.TestCase):
    def test_same_type_is_structural(self):
        report = check_compatibility(GraphArchitecture.starter(), GraphArchitecture.starter())
        self.assertTrue(report.compatible)
        self.assertEqual(report.level, "structural")
        self.assertIn("move_x", report.shared_channels)

    def test_different_types_are_compositional(self):
        report = check_compatibility(
            GraphArchitecture.starter(), ReflexArchitecture.starter()
        )
        self.assertTrue(report.compatible)
        self.assertEqual(report.level, "compositional")
        self.assertIn("move_x", report.shared_channels)
        self.assertIn("move_y", report.shared_channels)

    def test_silent_architecture_is_incompatible(self):
        report = check_compatibility(SilentArchitecture(), GraphArchitecture.starter())
        self.assertFalse(report.compatible)
        self.assertEqual(report.level, "incompatible")
        self.assertTrue(any("motor channel" in reason for reason in report.reasons))

    def test_missing_sensor_is_incompatible(self):
        report = check_compatibility(
            SonarArchitecture(),
            GraphArchitecture.starter(),
            available_sensors=("energy", "nearest_resource_dist"),
        )
        self.assertFalse(report.compatible)
        self.assertTrue(any("sonar" in reason for reason in report.reasons))

    def test_budget_overflow_is_incompatible(self):
        report = check_compatibility(
            GraphArchitecture.starter(),
            ReflexArchitecture.starter(),
            limits=Limits(max_components=5),
        )
        self.assertFalse(report.compatible)
        self.assertTrue(any("budget" in reason for reason in report.reasons))

    def test_report_serialises(self):
        report = check_compatibility(
            RuleTableArchitecture.starter(), GraphArchitecture.starter()
        )
        data = report.to_dict()
        self.assertIn("level", data)
        self.assertIn("shared_channels", data)
        self.assertIsInstance(data["reasons"], list)

    def test_incompatible_exception_carries_report(self):
        report = check_compatibility(SilentArchitecture(), SilentArchitecture())
        error = IncompatibleArchitectures(report)
        self.assertIs(error.report, report)
        self.assertIn("incompatible", str(error))


if __name__ == "__main__":
    unittest.main()
