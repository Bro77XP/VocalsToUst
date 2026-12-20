"""Tests for project_convert.py: whole projects from TuneLab Q (.tlpx) to OpenUTAU (.ustx) and back.

    python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cover_steps as cs          # noqa: E402
import project_convert as pc      # noqa: E402
import tunelab_project as tlq     # noqa: E402

try:
    import yaml                   # noqa: F401
except ImportError:               # pragma: no cover
    yaml = None


def _project(folder):
    """A small TuneLab Q project: a drawn vocal, an undrawn second voice, and an audio track."""
    audio = Path(folder) / "instrumental.wav"
    audio.write_bytes(b"RIFF")
    notes = [{"pos": float(i * 480), "dur": 480.0, "pitch": 60 + i, "lyric": w, "pronunciation": "",
              "properties": {}} for i, w in enumerate(["la", "li", "lo", "lu"])]
    line = []
    for x in range(0, 4 * 480, 10):
        line += [float(x), 60 + x // 480 + 0.3 * np.sin(x / 60.0)]
    vocal = {"type": "midi", "name": "Vocal", "pos": 960.0, "dur": 3840.0, "gain": 0.0, "pitchManualMode": True,
             "voice": {"type": "DiffSinger", "id": "Voice1"}, "properties": {}, "notes": notes,
             "pitch": [line], "vibratos": [], "automations": {}}
    second = dict(vocal, name="Second", notes=[dict(n, pitch=n["pitch"] - 5) for n in notes], pitch=[],
                  voice={"type": "DiffSinger", "id": "Voice0"})
    tracks = [tlq._track("Cover vocal", "Blue", [vocal], gain=1.5),
              tlq._track("Second", "#E5DB73", [second], gain=-10.0),
              tlq._track("Instrumental", "Green", [{"type": "audio", "name": "instrumental.wav", "pos": 0.0,
                                                    "dur": 9600.0, "gain": 0.0, "path": "instrumental.wav"}],
                         mute=True, export=False)]
    project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 100.0}],
               "timeSignatures": [{"barIndex": 0, "numerator": 3, "denominator": 4}], "tracks": tracks,
               "exportConfig": {}}
    path = Path(folder) / "song.tlpx"
    tlq.write_project(path, project)
    return path


@unittest.skipIf(yaml is None, "PyYAML is not installed")
class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        patches = [mock.patch.object(pc, "openutau_singers", return_value={"Voice1": ["01: normal"]}),
                   mock.patch.object(pc.tlq, "find_tunelab_voices", return_value=["Voice1"]),
                   mock.patch.object(pc, "_audio_ms", return_value=None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.tlpx = _project(self.folder.name)

    def test_tlpx_to_ustx_keeps_tracks_notes_and_pitch(self):
        target, notes = pc.convert(self.tlpx)
        self.assertEqual(target, self.tlpx.with_suffix(".ustx"))
        self.assertTrue(any("Voice0" in n and "Voice1" in n for n in notes))       # the missing voice is named
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        self.assertEqual([t["track_name"] for t in data["tracks"]], ["Cover vocal", "Second", "Instrumental"])
        self.assertEqual([t.get("singer") for t in data["tracks"]], ["Voice1", "Voice1", None])
        self.assertEqual(data["tracks"][1]["track_color"], "Yellow")
        self.assertEqual(data["tracks"][0]["volume"], 1.5)
        self.assertTrue(data["tracks"][2]["mute"])
        self.assertEqual(data["tempos"], [{"position": 0, "bpm": 100.0}])
        self.assertEqual(data["time_signatures"][0]["beat_per_bar"], 3)
        self.assertEqual(data["wave_parts"][0]["relative_path"], "instrumental.wav")
        self.assertEqual(data["wave_parts"][0]["track_no"], 2)
        first = data["voice_parts"][0]
        self.assertEqual(first["position"], 960)
        self.assertEqual([(n["position"], n["tone"], n["lyric"]) for n in first["notes"]],
                         [(0, 60, "la"), (480, 61, "li"), (960, 62, "lo"), (1440, 63, "lu")])
        # Drawn pitch: OpenUTAU's note + PITD gives the line back.
        notes_read, info = cs.read_ustx(target, "Cover vocal")
        dev = cs.deviation_from_curve(info["curve"], notes_read)
        tempos = info["tempos"]
        for x in (100, 700, 1300):
            want = 0.3 * np.sin(x / 60.0)
            got = float(dev(np.array([tempos.sec(960 + x) - tempos.sec(info["origin"])]))[0])
            self.assertAlmostEqual(got, want, delta=0.06)
        # Undrawn voice: no PITD, OpenUTAU's own slide and vibrato.
        second = data["voice_parts"][1]
        self.assertEqual(second["curves"], [])
        self.assertTrue(second["notes"][0]["pitch"]["snap_first"])

    def test_back_to_tlpx_gives_the_same_project(self):
        ustx, _ = pc.convert(self.tlpx)
        back, _ = pc.convert(ustx, out=Path(self.folder.name) / "back.tlpx")
        a, b = tlq.read_tlpx(self.tlpx), tlq.read_tlpx(back)
        self.assertEqual([t["name"] for t in a["tracks"]], [t["name"] for t in b["tracks"]])
        for ta, tb in zip(a["tracks"], b["tracks"]):
            self.assertAlmostEqual(ta["gain"], tb["gain"], places=2)
            self.assertEqual(ta["mute"], tb["mute"])
            for pa, pb in zip(ta["parts"], tb["parts"]):
                self.assertEqual(pa["type"], pb["type"])
                self.assertEqual(pa["pos"], pb["pos"])
                if pa["type"] == "audio":
                    self.assertEqual(Path(pb["path"]).name, "instrumental.wav")
                    continue
                self.assertEqual([(n["pos"], n["dur"], n["pitch"], n["lyric"]) for n in pa["notes"]],
                                 [(n["pos"], n["dur"], n["pitch"], n["lyric"]) for n in pb["notes"]])
                self.assertEqual(bool(pa["pitch"]), bool(pb["pitch"]))
        tempos = cs.TempoMap([(0, 100.0)])
        na, ia = cs.read_tlpx(self.tlpx, "Cover vocal")
        nb, ib = cs.read_tlpx(back, "Cover vocal")
        da, db = cs.deviation_from_lines(ia["lines"], na), cs.deviation_from_lines(ib["lines"], nb)
        secs = tempos.sec(np.arange(960 + 40, 960 + 1880, 20.0)) - tempos.sec(ia["origin"])
        both = np.isfinite(da(secs)) & np.isfinite(db(secs))
        self.assertGreater(both.mean(), 0.8)
        self.assertLess(np.max(np.abs(da(secs)[both] - db(secs)[both])), 0.08)
        self.assertEqual(b["exportConfig"]["fileName"], "back_vocal")

    def test_breaths_stay_out_of_tlpx_unless_kept(self):
        ustx, _ = pc.convert(self.tlpx)
        data = yaml.safe_load(ustx.read_text(encoding="utf-8"))
        data["voice_parts"][0]["notes"].insert(0, dict(data["voice_parts"][0]["notes"][0], position=-480,
                                                       lyric="AP"))
        ustx.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        out, notes = pc.convert(ustx, out=Path(self.folder.name) / "a.tlpx")
        self.assertTrue(any("breath" in n for n in notes))
        lyrics = [n["lyric"] for n in tlq.read_tlpx(out)["tracks"][0]["parts"][0]["notes"]]
        self.assertNotIn("AP", lyrics)
        out, _ = pc.convert(ustx, out=Path(self.folder.name) / "b.tlpx", keep_breaths=True)
        lyrics = [n["lyric"] for n in tlq.read_tlpx(out)["tracks"][0]["parts"][0]["notes"]]
        self.assertEqual(lyrics[0], "AP")

    def test_existing_file_is_backed_up(self):
        target = self.tlpx.with_suffix(".ustx")
        target.write_text("old", encoding="utf-8")
        pc.convert(self.tlpx)
        copies = list((target.parent / "backup").glob("song *.ustx"))
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0].read_text(encoding="utf-8"), "old")

    def test_launcher_direction_filter(self):
        self.assertEqual(pc.main([str(self.tlpx), "--to", "tlpx"]), 1)       # a .tlpx does not become a .tlpx
        self.assertFalse(self.tlpx.with_suffix(".ustx").exists())
        self.assertEqual(pc.main([str(self.tlpx), "--to", "ustx"]), 0)
        self.assertTrue(self.tlpx.with_suffix(".ustx").exists())


class Voices(unittest.TestCase):
    def test_pick_voice(self):
        self.assertEqual(pc.pick_voice("Voice1", ["Voice1", "Other"]), ("Voice1", None))
        self.assertEqual(pc.pick_voice("voice1", ["Voice1"])[0], "Voice1")
        use, note = pc.pick_voice("Voice0", ["Voice1", "Other"], fallback="Other")
        self.assertEqual(use, "Other")
        self.assertIn("Voice0", note)
        self.assertEqual(pc.pick_voice("Voice0", ["Voice1"], chosen="Mine"), ("Mine", None))
        self.assertEqual(pc.pick_voice("Voice0", []), ("Voice0", None))          # nothing known: leave it

    def test_colors(self):
        self.assertEqual(pc.openutau_color("Blue"), "Blue")
        self.assertEqual(pc.openutau_color("light green"), "Light Green")
        self.assertEqual(pc.openutau_color("#E5DB73"), "Yellow")
        self.assertEqual(pc.openutau_color(None), "Blue")


if __name__ == "__main__":
    unittest.main()
