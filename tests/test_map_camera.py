"""Camera maths of the single world map."""

import unittest

from god_mode.map_camera import MapCamera


class MapCameraTests(unittest.TestCase):
    def make(self, n=48, w=800, h=400):
        cam = MapCamera(n)
        cam.set_viewport(w, h)
        return cam

    def test_default_is_medium_zoom_and_following(self):
        cam = self.make()
        self.assertTrue(cam.follow)
        self.assertAlmostEqual(cam.scale, 12.0)
        self.assertGreater(cam.scale, cam.fit_scale())

    def test_zoom_range_is_whole_world_to_about_30px(self):
        cam = self.make()
        for _ in range(40):
            cam.zoom_at(1.5)
        self.assertAlmostEqual(cam.scale, 30.0)
        for _ in range(80):
            cam.zoom_at(0.5)
        self.assertAlmostEqual(cam.scale, cam.fit_scale())
        self.assertTrue(cam.is_whole_world())

    def test_zoom_toward_cursor_keeps_the_point_under_the_cursor(self):
        cam = self.make(n=200)
        before = cam.screen_to_world(600, 100)
        cam.zoom_at(1.6, 600, 100)
        after = cam.screen_to_world(600, 100)
        self.assertAlmostEqual(before[0], after[0], places=6)
        self.assertAlmostEqual(before[1], after[1], places=6)

    def test_screen_world_round_trip_across_the_torus_edge(self):
        cam = self.make(n=48)
        cam.cx, cam.cy = 1.0, 47.0
        for cell in ((0, 0), (47, 47), (5, 30), (24, 24)):
            sx, sy = cam.world_to_screen(cell[0], cell[1])
            wx, wy = cam.screen_to_world(sx, sy)
            self.assertAlmostEqual(wx, cell[0], places=6)
            self.assertAlmostEqual(wy, cell[1], places=6)

    def test_panning_turns_follow_off(self):
        cam = self.make()
        cam.pan_pixels(30, -10)
        self.assertFalse(cam.follow)

    def test_small_canvas_default_never_below_fit(self):
        cam = self.make(n=48, w=200, h=150)
        self.assertGreaterEqual(cam.scale, cam.fit_scale())


if __name__ == "__main__":
    unittest.main()
