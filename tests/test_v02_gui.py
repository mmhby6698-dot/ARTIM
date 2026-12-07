import unittest


class GuiSmokeTests(unittest.TestCase):
    def test_interface_imports_without_opening_a_window(self):
        import god_mode.interface as interface

        self.assertTrue(hasattr(interface, "BazoShoGUI"))
        for method in (
            "gui_spawn_with_arch",
            "gui_replace_architecture",
            "gui_save_architecture",
            "gui_revert_architecture",
            "gui_compare_architectures",
            "gui_refresh_species",
            "gui_restore_species",
            "gui_show_genealogy",
            "gui_generation_changes",
            "gui_refresh_worlds",
            "gui_activate_world",
            "gui_create_world",
            "gui_step_world",
            "gui_toggle_world_pause",
            "gui_set_world_speed",
            "gui_branch_world",
            "gui_save_world",
            "gui_load_world",
            "gui_compare_worlds",
            "gui_transfer_world",
            "gui_step_all_worlds",
            "gui_evaluate_architecture",
            "gui_metacognitive_replacement",
            "gui_metacognitive_variant",
            "gui_metacognition_history",
            "gui_metacognition_rollback",
            "gui_security_probe",
        ):
            self.assertTrue(hasattr(interface.BazoShoGUI, method))


if __name__ == "__main__":
    unittest.main()
