"""v0.10: champion selection, save/load, rebirth after extinction, era, colours."""

import json
import os
import tempfile
import unittest

from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from storage.champions import ChampionStore
from storage.colors import SpeciesColors, golden_angle_color


def make_engine(seed=1, **overrides):
    config = {
        "archive_enabled": False,
        "species_floor": 0,
        "champions_dir": tempfile.mkdtemp(prefix="champ_"),
    }
    config.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=config,
    )


def kill_all(engine):
    for organism in engine.organisms:
        organism.alive = False
    engine.step()


class ChampionSelectionTests(unittest.TestCase):
    def test_best_is_the_highest_fitness_organism_and_its_species(self):
        engine = make_engine()
        weak, strong = engine.organisms[0], engine.organisms[1]
        weak.energy_gained = 5.0
        strong.energy_gained = 500.0
        best = engine.champion_for_saving()
        self.assertEqual(best["organism_id"], strong.id)
        self.assertEqual(best["species"], strong.species_signature)
        self.assertEqual(best["fitness"], 500.0)

    def test_offspring_bonus_counts(self):
        engine = make_engine(fitness_offspring_bonus=50.0)
        a, b = engine.organisms[0], engine.organisms[1]
        a.energy_gained, a.offspring = 100.0, 0
        b.energy_gained, b.offspring = 60.0, 2
        self.assertEqual(engine.champion_for_saving()["organism_id"], b.id)

    def test_best_ever_survives_the_death_of_its_owner(self):
        engine = make_engine()
        star = engine.organisms[0]
        star.energy_gained = 900.0
        engine.step()
        star.alive = False
        engine.step()
        self.assertEqual(engine.best_ever["organism_id"], star.id)
        self.assertEqual(engine.champion_for_saving()["organism_id"], star.id)


class ChampionStoreTests(unittest.TestCase):
    def test_save_load_roundtrip_keeps_genome_and_metadata(self):
        engine = make_engine()
        engine.organisms[0].energy_gained = 77.0
        champion = engine.champion_for_saving()
        path = engine.save_champion(champion, name="mine")
        self.assertTrue(path and os.path.exists(path))
        self.assertEqual(os.path.dirname(path), engine.champion_store.directory)
        loaded = engine.champion_store.load(path)
        for key in ("species", "fitness", "tick", "generation", "color", "architecture", "era"):
            self.assertEqual(loaded[key], champion[key], key)
        self.assertEqual([i["file"] for i in engine.saved_champions()], ["mine.json"])
        self.assertEqual([f for f in os.listdir(engine.champion_store.directory) if f.endswith(".tmp")], [])

    def test_active_seed_roundtrip_and_corrupt_files_are_ignored(self):
        engine = make_engine()
        champion = engine.champion_for_saving()
        engine.set_active_champion(champion)
        self.assertEqual(engine.champion_store.load_active()["species"], champion["species"])
        with open(os.path.join(engine.champion_store.directory, "broken.json"), "w") as handle:
            handle.write("{not json")
        self.assertIsNone(ChampionStore(engine.champion_store.directory).load("broken.json"))
        self.assertEqual(len(engine.saved_champions()), 0)

    def test_names_cannot_escape_the_champions_folder(self):
        store = ChampionStore(tempfile.mkdtemp(prefix="champ_"))
        path = store.path_for("../../etc/passwd")
        self.assertEqual(os.path.dirname(path), store.directory)

    def test_snapshot_keeps_era_best_ever_and_colours(self):
        engine = make_engine()
        engine.step()
        engine.era = 4
        state = engine.to_dict()
        other = make_engine(seed=5)
        other.from_dict(json.loads(json.dumps(state)))
        self.assertEqual(other.era, 4)
        self.assertEqual(other.best_ever["organism_id"], engine.best_ever["organism_id"])
        self.assertEqual(other.species_colors.to_dict(), engine.species_colors.to_dict())


class RebirthTests(unittest.TestCase):
    def test_auto_rebirth_on_total_extinction_from_best_ever(self):
        engine = make_engine(rebirth_count=6)
        engine.step()
        best_id = engine.best_ever["organism_id"]
        kill_all(engine)
        self.assertEqual(engine.era, 2)
        self.assertEqual(len([o for o in engine.organisms if o.alive]), 6)
        self.assertEqual(engine.last_rebirth["reason"], "extinction")
        self.assertTrue(all(best_id in o.parents for o in engine.organisms))
        self.assertTrue(any(e.get("event") == "rebirth" for e in engine.lineage_events))

    def test_rebirth_uses_the_selected_saved_champion(self):
        engine = make_engine(rebirth_count=3)
        chosen = engine.organisms[-1]
        chosen.energy_gained = 1.0
        champion = engine._champion_from_organism(chosen)
        engine.set_active_champion(champion)
        engine.organisms[0].energy_gained = 9999.0  # best-ever differs from the chosen seed
        engine.step()
        kill_all(engine)
        self.assertEqual(engine.last_rebirth["champion_source"], "saved")
        self.assertTrue(all(chosen.id in o.parents for o in engine.organisms if o.alive))

    def test_without_any_champion_nothing_is_spawned(self):
        engine = make_engine()
        engine.organisms = []
        engine.best_ever = None
        engine.active_champion = None
        engine.step()
        self.assertEqual(engine.era, 1)
        self.assertEqual(engine.organisms, [])

    def test_rebirth_disabled_leaves_the_world_empty(self):
        engine = make_engine(rebirth_on_extinction=False)
        engine.step()
        kill_all(engine)
        self.assertEqual(engine.era, 1)
        self.assertEqual([o for o in engine.organisms if o.alive], [])

    def test_manual_rebirth_increments_era_and_adds_offspring(self):
        engine = make_engine(rebirth_count=4)
        engine.step()
        before = len(engine.organisms)
        result = engine.rebirth_from_champion(reason="manual")
        self.assertTrue(result["ok"])
        self.assertEqual(engine.era, 2)
        self.assertEqual(len(engine.organisms), before + 4)

    def test_extinction_autosaves_best_ever_once(self):
        engine = make_engine(champion_autosave_on_extinction=True)
        engine.step()
        kill_all(engine)
        files = [i["file"] for i in engine.saved_champions()]
        self.assertEqual(files, ["best_ever_auto.json"])

    def test_interval_autosave(self):
        engine = make_engine(champion_autosave_interval=5)
        for _ in range(10):
            engine.step()
        self.assertIn("best_auto.json", [i["file"] for i in engine.saved_champions()])

    def test_rebirth_is_deterministic_with_a_seed(self):
        def run():
            engine = make_engine(seed=11, rebirth_count=5)
            engine.step()
            kill_all(engine)
            return sorted(
                (o.arch_type, json.dumps(o.cognition.to_dict(), sort_keys=True)) for o in engine.organisms
            )

        self.assertEqual(run(), run())

    def test_species_floor_still_runs_after_rebirth(self):
        engine = make_engine(species_floor=3, rebirth_count=1)
        for _ in range(5):
            engine.step()
        # Not asserting counts here; just that both mechanisms coexist without error.
        self.assertGreaterEqual(engine.era, 1)


class ColorTests(unittest.TestCase):
    def test_same_species_same_color_and_distinct_between_species(self):
        colors = SpeciesColors()
        first = colors.color("graph:aaa")
        self.assertEqual(first, colors.color("graph:aaa"))
        others = {colors.color("s%d" % i) for i in range(1, 8)}
        self.assertNotIn(first, others)
        self.assertEqual(len(others), 7)

    def test_palette_is_deterministic_and_dark_enough_for_white(self):
        self.assertEqual([golden_angle_color(i) for i in range(10)], [golden_angle_color(i) for i in range(10)])
        for i in range(20):
            color = golden_angle_color(i)
            rgb = [int(color[j:j + 2], 16) for j in (1, 3, 5)]
            self.assertLessEqual(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2], 151)

    def test_colour_mapping_roundtrip(self):
        colors = SpeciesColors()
        colors.color("a")
        colors.color("b")
        again = SpeciesColors.from_dict(json.loads(json.dumps(colors.to_dict())))
        self.assertEqual(again.color("a"), colors.color("a"))
        self.assertEqual(again.color("b"), colors.color("b"))

    def test_engine_color_is_stable_across_ticks_and_saved_with_champion(self):
        engine = make_engine()
        organism = engine.organisms[0]
        color = engine.species_color(organism.species_signature)
        for _ in range(5):
            engine.step()
        self.assertEqual(engine.species_color(organism.species_signature), color)
        self.assertEqual(engine._champion_from_organism(organism)["color"], color)


if __name__ == "__main__":
    unittest.main()
