"""Unit tests use generated arrays. No user files or model download needed."""

import unittest
import snow
import numpy as np
from engine import Person, Scan, camera, select
from motion import compute, turns, flex
from media import map_sdr
from graphics import draw
from types import SimpleNamespace


def person(x, y, h, idx):
    k = np.array(
        [
            (0, -0.43),
            (-0.05, -0.43),
            (0.05, -0.43),
            (-0.09, -0.42),
            (0.09, -0.42),
            (-0.1, -0.25),
            (0.1, -0.25),
            (-0.17, -0.1),
            (0.17, -0.1),
            (-0.25, 0.0),
            (0.25, 0.0),
            (-0.09, 0),
            (0.09, 0),
            (-0.1, 0.19),
            (0.1, 0.19),
            (-0.14, 0.41),
            (0.14, 0.41),
        ]
    )
    return Person(
        np.array([x, y, h * 0.55, h]),
        np.c_[k * h + [x, y], np.ones(17)],
        idx,
        0.9,
        np.array([20.0, 30.0, 50.0]),
    )


def scene(n=100):
    return Scan(
        [[person(120 + i, 500, 80, 1), person(500, 600, 130, 2)] for i in range(n)],
        np.arange(n) / 30,
        720,
        1280,
        30,
        set(),
        [],
    )


class Checks(unittest.TestCase):
    def test_snow_motion_and_bystander(self):
        rows = []
        for i in range(45):
            y = np.full((280, 420), 190, np.uint8)
            y[125:177, 45 + 3 * i : 69 + 3 * i] = 34
            if i >= 10:
                y[114:200, 345:390] = 45
            rows.append(snow.proposals(y))
        d = snow.trace(rows, y.shape, 30, {})
        np.testing.assert_allclose(d[:, 0], 57 + np.arange(45) * 3, atol=2)
        manual = snow.trace(rows, y.shape, 30, {25: np.array([367, 157, 45, 86])})
        self.assertTrue((manual[11:, 0] > 340).all())

    def test_snow_gap(self):
        s = scene()
        d = np.tile([360.0, 640, 36, 75, 1500], (100, 1))
        d[40:55] = np.nan
        st = np.full(100, "bridge", dtype="U10")
        path, targets = snow.framing(s, d, st, [], 0.26, None, {})
        self.assertTrue(np.allclose(path[:, 2], path[0, 2]))
        self.assertTrue(np.isfinite(targets).all())
        d[10:90] = np.nan
        path, targets = snow.framing(s, d, st, [], 0.26, None, {})
        self.assertGreater(path[50, 2], 0.95)
        self.assertTrue(np.isnan(targets[50]).all())

    def test_crop_coords(self):
        p = person(30, 60, 80, 1)
        p.kp[2] = 0
        q = snow.match(
            [person(150, 100, 80, 2), p], np.array([500.0, 300.0]), 530, 360, 30, 80
        )
        np.testing.assert_allclose(q.box[:2], [530, 360])
        np.testing.assert_allclose(q.kp[0, :2], [530, 325.6])
        self.assertEqual(q.kp[2, 2], 0)
        self.assertIsNone(
            snow.match([person(200, 20, 80, 2)], np.zeros(2), 30, 60, 30, 80)
        )

    def test_mirror(self):
        p = person(150, 240, 165, 1)
        q = person(490, 240, 165, 1)
        expected = p.kp.copy()
        snow.reflect(q, 640)
        np.testing.assert_allclose(q.kp[5:], expected[5:])
        q.kp[16, 0] += 45
        r = snow.consensus(p, q)
        self.assertEqual(r.kp[16, 2], 0.0)
        self.assertGreater(r.kp[15, 2], 0.9)
        self.assertIsNone(snow.consensus(p, person(330, 240, 165, 2)))

    def test_single_frame_leg_swap(self):
        s = scene(20)
        people = [r[0] for r in s.frames]
        expected = people[9].kp.copy()
        people[9].kp[13:17] = people[9].kp[[14, 13, 16, 15]]
        pts, _, _ = compute(s, people, set())
        np.testing.assert_allclose(pts[9, 13:], expected[13:, :2], atol=0.01)

    def test_conflicting_knee(self):
        s = scene(20)
        people = [r[0] for r in s.frames]
        people[9].kp[13, 0] += 28
        pts, c, d = compute(s, people, set())
        self.assertTrue(np.isnan(d["knee_L"][9]))
        self.assertTrue(np.isfinite(d["knee_L"][8]))
        self.assertEqual(c[9, 13], 0.0)

    def test_shortened_forearm(self):
        s = scene(5)
        people = [r[0] for r in s.frames]
        for p in people:
            p.kp[10, :2] = p.kp[8, :2] + 0.2
        pts, c, d = compute(s, people, set())
        self.assertFalse(np.isfinite(d["wrist_delta_pct"]).any())
        self.assertTrue(np.isfinite(pts[:, 8, :]).all())

    def test_velocity_and_cut(self):
        s = scene(28)
        people = [r[0] for r in s.frames]
        for i, p in enumerate(people):
            p.kp[:, 0] += i * 7 + (150 if i >= 14 else 0)
        pts, c, d = compute(s, people, {14})
        np.testing.assert_allclose(
            pts, np.array([p.kp[:, :2] for p in people]), atol=0.0001
        )

    def test_square_sample(self):
        import av
        from media import scaled_frame

        f = av.VideoFrame(360, 640, "yuv420p")
        from media import plane

        plane(f.planes[0])[:] = 0
        plane(f.planes[0])[310:330, 170:190] = 200
        f.pts = 0
        from fractions import Fraction

        f.time_base = Fraction(1, 25)
        out = scaled_frame(f, (0.5, 0.5, 0.5), 180, 180, square=True)
        self.assertEqual((plane(out.planes[0]) > 100).sum(), 400)

    def test_clip_and_preview(self):
        import av, tempfile
        from pathlib import Path
        from fractions import Fraction
        from preview import Decoder
        from media import selected_frames, video_stream, render

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.mp4"
            dst = Path(td) / "selected.mp4"
            with av.open(str(src), "w") as out:
                v = out.add_stream("libx264", rate=24)
                v.width, v.height, v.pix_fmt = 160, 240, "yuv420p"
                for i in range(48):
                    f = av.VideoFrame.from_ndarray(
                        np.full((240, 160, 3), i * 4, dtype=np.uint8), format="rgb24"
                    )
                    f.pts = i
                    f.time_base = Fraction(1, 24)
                    for pkt in v.encode(f):
                        out.mux(pkt)
                for pkt in v.encode():
                    out.mux(pkt)
            player = Decoder(src)
            try:
                self.assertAlmostEqual(player.read(1.5)[0], 1.5)
                self.assertAlmostEqual(player.read(0.5)[0], 0.5)
                self.assertEqual(player.read(0)[1].size, (160, 240))
            finally:
                player.close()
            clip = (0.75, 1.5)
            with av.open(str(src)) as a:
                times = [f.time for f in selected_frames(a, video_stream(a), clip)]
            np.testing.assert_allclose(times, np.arange(18, 36) / 24.0)
            render(src, dst, np.tile([0.5, 0.5, 1.0], (18, 1)), clip=clip)
            with av.open(str(dst)) as a:
                times = [f.time for f in a.decode(video=0)]
            np.testing.assert_allclose(times, np.arange(18) / 24.0)

    def test_id(self):
        s = scene()
        picks = select(s, {50: s.frames[50][0].box}, set())
        self.assertTrue(all(p.ident == 1 for p in picks))

    def test_cut(self):
        s = scene()
        for i in range(50, 100):
            s.frames[i] = []
        chosen = select(s, {}, [50])
        path, stat = camera(s, chosen, {}, [50], 0.26)
        np.testing.assert_allclose(path[50:, 2], 1)
        self.assertEqual(stat[50], "wide")
        self.assertLess(path[49, 2], 0.9)

    def test_geometry(self):
        s = scene()
        chosen = select(s, {}, set())
        path, _ = camera(s, chosen, {}, set(), 0.26)
        self.assertTrue(np.all(path[:, 2] >= 1 / 2.2))
        self.assertTrue(np.all(path[:, :2] >= path[:, 2:] / 2))
        self.assertTrue(np.all(path[:, :2] <= 1 - path[:, 2:] / 2))
        a = np.array([[0.0, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(
            flex(a, a + [40, 0], np.array([[80, 0], [40, 40]])), [0, 90]
        )

    def test_rear_view(self):
        s = scene(5)
        chosen = [r[0] for r in s.frames]
        for q in chosen:
            q.kp[0, 2] = 0
        for q in chosen[1:]:
            q.kp[3:5, 2] = 0
        chosen[2].kp[9, 2] = 0
        chosen[3].kp[15, 2] = 0
        pts, _, d = compute(s, chosen, set())
        self.assertTrue(np.isnan(pts[:, 0]).all())
        self.assertEqual(d["com_head_source"].tolist(), [2, 3, 3, 0, 3])
        self.assertEqual(d["com_arm_fallback"][2], 1)
        self.assertTrue(np.isnan(d["wrist_delta_pct"][2]))
        self.assertEqual(
            np.isfinite(d["com_dx_pct"]).tolist(), [True, True, True, False, True]
        )
        self.assertTrue(np.isnan(d["knee_L"][3]))

    def test_conf(self):
        s = scene(4)
        chosen = select(s, {}, set())
        chosen[1].kp[15, 2] = 0.01
        chosen[2] = None
        pts, _, d = compute(s, chosen, set())
        self.assertFalse(np.isfinite(pts[1, 15, 0]))
        self.assertTrue(np.isnan(d["knee_L"][1]))
        self.assertTrue(np.isfinite(d["knee_R"][1]))
        self.assertTrue(np.isnan(d["com_x_px"][2]))

    def test_turns(self):
        t = np.arange(300) / 30
        d = turns(20 * np.sin(np.pi * t), t, 30, [(0, len(t))])
        self.assertEqual(np.nanmax(d["turn"]), 10)
        self.assertAlmostEqual(np.nanmedian(d["turns_min"]), 60, places=0)
        self.assertFalse(np.isfinite(turns(t * 0, t, 30, [(0, 300)])["turn"]).any())

    def test_hdr(self):
        for trc in (16, 18):
            a = map_sdr(np.arange(16.0, 236), 128, 128, trc, False, True)[0]
            self.assertTrue(np.all(np.diff(a) >= -1e-10))

    def test_overlay(self):
        s = scene(5)
        chosen = select(s, {}, set())
        path, stat = camera(s, chosen, {}, set(), 0.26)
        info = (s, chosen, path, stat, *compute(s, chosen, set()), set())
        for h, w in [(640, 360), (360, 640), (480, 480)]:
            rgb = np.zeros((h, w, 3), np.uint8)
            for mode in ("skeleton", "analysis"):
                painted = draw(
                    rgb, 2, info, SimpleNamespace(trail=True, angles=True), mode
                )
                self.assertEqual(painted.shape, rgb.shape)
                self.assertTrue(painted.any())


if __name__ == "__main__":
    unittest.main()
