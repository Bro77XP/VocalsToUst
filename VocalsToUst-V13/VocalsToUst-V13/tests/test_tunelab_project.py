"""Tests for tunelab_project.py (needs only numpy).

    python -m unittest discover -s tests
"""
import sys
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tunelab_project as tlq  # noqa: E402

TPS = 960.0            # ticks per second at 120 bpm


def note(start, end, pitch, lyric="la"):
    return {"pos": float(start), "dur": float(end - start), "pitch": pitch, "lyric": lyric,
            "pronunciation": "", "properties": {}}


def line(start, end, value, step=5):
    """A flat (or, with a function, shaped) pitch line from start to end tick."""
    out = []
    for x in range(int(start), int(end) + 1, step):
        out += [float(x), float(value(x) if callable(value) else value)]
    return out


def value_at(lines, tick):
    for l in lines:
        xs, ys = l[0::2], l[1::2]
        if xs[0] <= tick <= xs[-1]:
            return float(np.interp(tick, xs, ys))
    return None


def steepest(lines):
    """Largest slope in the lines, semitones per second."""
    worst = 0.0
    for l in lines:
        xs, ys = np.asarray(l[0::2]), np.asarray(l[1::2])
        worst = max(worst, float(np.max(np.abs(np.diff(ys)) / (np.diff(xs) / TPS))))
    return worst


class Cbor(unittest.TestCase):
    def test_round_trip(self):
        data = {"version": 0, "name": "café", "flag": True, "none": None, "big": 1 << 40, "negative": -7,
                "float": 440.5, "list": [1, 2.5, "x", [False]], "nested": {"a": {"b": []}}}
        value, end = tlq.uncbor(tlq.cbor(data))
        self.assertEqual(value, data)
        self.assertEqual(end, len(tlq.cbor(data)))

    def test_numpy_numbers(self):
        value, _ = tlq.uncbor(tlq.cbor({"i": np.int64(5), "f": np.float32(1.5)}))
        self.assertEqual(value, {"i": 5, "f": 1.5})

    def test_byte_string(self):
        # uncbor reads byte strings (a project saved by TuneLab Q may hold one): cbor must write them back.
        value, _ = tlq.uncbor(tlq.cbor({"blob": b"\x00\x01\xff", "more": bytearray(b"ab")}))
        self.assertEqual(value, {"blob": b"\x00\x01\xff", "more": b"ab"})

    def test_indefinite_length(self):
        # TuneLab Q's own saves use indefinite-length maps, lists and strings.
        data = b"\xbf" + tlq.cbor("k") + b"\x9f\x01\x02\xff" + tlq.cbor("s") + b"\x7f" + tlq.cbor("ab") \
            + tlq.cbor("c") + b"\xff\xff"
        self.assertEqual(tlq.uncbor(data)[0], {"k": [1, 2], "s": "abc"})


class Lyrics(unittest.TestCase):
    def test_hint_is_taken_out(self):
        self.assertEqual(tlq.clean_lyric("forgotten[f er g aa t ax n]"), "forgotten")
        self.assertEqual(tlq.clean_lyric("+~"), "+~")
        self.assertEqual(tlq.clean_lyric("[only a hint]"), "[only a hint]")


class Joints(unittest.TestCase):
    """Where a drawn line meets undrawn singing, the pitch must not jump."""

    def test_line_at_its_note_is_left_alone(self):
        notes = [note(0, 2000, 60)]
        lines = [line(500, 1500, 60.2)]
        out, changed = tlq.settle_joints(lines, notes, TPS)
        self.assertEqual(changed, 0)
        self.assertEqual(out, lines)

    def test_whole_phrase_line_is_left_alone(self):
        # Starts and ends in silence: the singer's scoop into the phrase is no joint.
        notes = [note(1000, 2000, 60)]
        lines = [line(1000, 2000, lambda x: 55.0 + 5.0 * min(1.0, (x - 1000) / 300))]
        out, changed = tlq.settle_joints(lines, notes, TPS)
        self.assertEqual(changed, 0)
        self.assertEqual(out, lines)

    def test_dive_inside_a_held_note_is_dropped(self):
        # A 0.14 s scrap a fifth below a held note with undrawn singing around it (a tracking error).
        notes = [note(0, 2000, 61)]
        out, changed = tlq.settle_joints([line(900, 1035, 54.0)], notes, TPS)
        self.assertEqual(out, [])
        self.assertGreater(changed, 0)

    def test_short_line_at_its_note_is_kept(self):
        notes = [note(0, 2000, 61)]
        lines = [line(900, 1035, 61.3)]
        self.assertEqual(tlq.settle_joints(lines, notes, TPS)[0], lines)

    def test_far_end_is_cut_back_and_gets_a_glide(self):
        # The line starts a fifth under its note and climbs to it; before it the note is undrawn.
        notes = [note(0, 4000, 69)]
        rise = lambda x: 62.0 + 7.0 * min(1.0, (x - 1000) / 400)          # noqa: E731
        out, changed = tlq.settle_joints([line(1000, 3000, rise)], notes, TPS)
        self.assertGreater(changed, 0)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0][1], 69.0, places=2)              # it now starts at the note's pitch
        self.assertLess(steepest(out), 150.0)                           # ... and moves like a voice
        self.assertAlmostEqual(value_at(out, 2500), 69.0, places=1)    # the rest is as it was
        self.assertGreaterEqual(min(out[0][1::2]), 69.0 - tlq.JOINT_FAR - 0.01)

    def test_small_step_gets_a_glide_into_the_undrawn_side(self):
        notes = [note(0, 4000, 64)]
        out, changed = tlq.settle_joints([line(1000, 3000, 65.5)], notes, TPS)
        self.assertEqual(changed, 2)
        xs, ys = out[0][0::2], out[0][1::2]
        self.assertLess(xs[0], 1000)                                    # drawn into the undrawn side
        self.assertGreater(xs[-1], 3000)
        self.assertAlmostEqual(ys[0], 64.0, places=2)
        self.assertAlmostEqual(ys[-1], 64.0, places=2)
        self.assertAlmostEqual(value_at(out, 2000), 65.5, places=2)    # the line itself is untouched
        self.assertLess(steepest(out), 100.0)

    def test_line_ending_before_a_leap_goes_down_with_it(self):
        # The line ends shortly before a leap down of more than an octave, where TuneLab Q's own
        # pitch is already on its way: the line is drawn on down to the next note, no faster
        # than a voice moves (a glide that ran into the next note on its own took 60 ms).
        notes = [note(0, 1000, 69), note(1000, 2000, 53)]
        out, _ = tlq.settle_joints([line(0, 975, 68.3)], notes, TPS)
        xs, ys = np.asarray(out[0][0::2]), np.asarray(out[0][1::2])
        self.assertGreater(xs[-1], 1000.0)
        self.assertAlmostEqual(ys[-1], 53.0, places=1)                  # it ends where TuneLab Q sings
        self.assertLess(float(np.max(np.diff(ys[xs >= 975]))), 0.02)    # ... having only gone down
        self.assertGreaterEqual(float(ys.min()), 52.99)
        self.assertLess(steepest(out), 260.0)

    def test_slide_into_the_next_note_is_kept(self):
        # The singer slides down to the next note early; the tracker loses the pitch 40 ms before
        # the note change. Cutting that slide off left a dip and a hard step at the change.
        notes = [note(0, 1000, 70), note(1000, 1150, 66), note(1150, 1700, 69)]
        slide = lambda x: 70.0 - 3.8 * min(1.0, max(0.0, (x - 820) / 140))  # noqa: E731
        out, changed = tlq.settle_joints([line(100, 960, slide)], notes, TPS)
        self.assertEqual(len(out), 1)
        xs, ys = np.asarray(out[0][0::2]), np.asarray(out[0][1::2])
        self.assertAlmostEqual(value_at(out, 940), slide(940), places=1)   # the slide is as it was
        through = ys[(xs >= 960) & (xs <= 1080)]                            # ... and goes on at the next note,
        self.assertLess(float(through.max()), 66.8)                         # not back up to the one it left
        self.assertGreater(float(through.min()), 65.9)
        self.assertGreater(xs[-1], 1150.0)                                  # on through the change after it
        self.assertAlmostEqual(ys[-1], 69.0, places=1)
        self.assertLess(steepest(out), 100.0)

    def test_two_lines_off_the_note_alike_keep_their_level(self):
        # The tracker lost a held pitch for a moment: no dive to the note's own pitch and back.
        notes = [note(0, 4000, 64)]
        out, _ = tlq.settle_joints([line(500, 1500, 66.0), line(1650, 2500, 66.0)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(value_at(out, 1575), 66.0, places=1)

    def test_lines_drawn_as_one_still_reach_the_note_between(self):
        # Too little would be left undrawn between the two lines, so they are drawn as one - by
        # way of the note that lies between them, not in one long slide past it.
        notes = [note(0, 1000, 64), note(1000, 1250, 68), note(1250, 2000, 69)]
        out, _ = tlq.settle_joints([line(100, 995, 62.0), line(1230, 1900, 69.0)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(value_at(out, 1140), 68.0, delta=0.3)
        self.assertLess(steepest(out), 100.0)

    def test_line_stopping_just_before_the_singing_does_holds_its_pitch(self):
        # 5 ms of the note were left undrawn at its end: one frame at the note's own pitch, 2.5 st away.
        out, _ = tlq.settle_joints([line(300, 995, 60.5)], [note(0, 1000, 58)], TPS)
        self.assertEqual(out[0][-2:], [1000.0, 60.5])
        again, changed = tlq.settle_joints(out, [note(0, 1000, 58)], TPS)
        self.assertEqual((again, changed), (out, 0))

    def test_second_pass_changes_nothing(self):
        notes = [note(0, 1000, 70), note(1000, 1150, 66), note(1150, 1700, 69), note(1700, 2400, 64),
                 note(2400, 2700, 67), note(2700, 3600, 62), note(3700, 4500, 60)]
        slide = lambda x: 70.0 - 3.8 * min(1.0, max(0.0, (x - 820) / 140))  # noqa: E731
        lines = [line(100, 960, slide), line(1300, 1650, 69.4), line(1800, 2380, 66.0), line(2480, 2650, 61.0),
                 line(2800, 3300, 62.2), line(3420, 3590, 65.5), line(3760, 4400, 60.0)]
        once, changed = tlq.settle_joints(lines, notes, TPS)
        self.assertGreater(changed, 0)
        twice, changed = tlq.settle_joints(once, notes, TPS)
        self.assertEqual(changed, 0)
        self.assertEqual(twice, once)

    def test_note_between_two_lines_is_still_sung(self):
        # Two lines at their own notes with a short note a fifth higher between them: drawn as
        # one, up to that note and back - not past it at the level the lines' ends had beside
        # the note changes (half-way there).
        notes = [note(0, 1000, 60), note(1000, 1300, 67), note(1300, 2300, 60)]
        out, changed = tlq.settle_joints([line(100, 990, 60.0), line(1310, 2200, 60.0)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertEqual(changed, 2)
        self.assertAlmostEqual(value_at(out, 1150), 67.0, delta=0.15)
        self.assertAlmostEqual(value_at(out, 500), 60.0, places=2)      # the lines themselves are as they were
        self.assertAlmostEqual(value_at(out, 2000), 60.0, places=2)
        self.assertLess(steepest(out), 150.0)

    def test_short_undrawn_stretch_on_a_held_note_is_drawn_through(self):
        # Both lines are where TuneLab Q is expected to sing, 0.42 s apart. Its pitch model is not
        # always there: drawn as one, from the one line's pitch over to the other's.
        notes = [note(0, 3000, 60)]
        out, changed = tlq.settle_joints([line(0, 1000, 60.2), line(1400, 3000, 59.9)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertEqual(changed, 2)
        self.assertEqual((out[0][0], out[0][-2]), (0.0, 3000.0))
        between = [value_at(out, x) for x in range(1000, 1401, 50)]
        self.assertTrue(all(59.9 - 1e-6 <= v <= 60.2 + 1e-6 for v in between))
        self.assertTrue(all(b <= a + 1e-6 for a, b in zip(between, between[1:])))    # one way only
        self.assertLess(steepest(out), 5.0)
        self.assertEqual(tlq.settle_joints(out, notes, TPS), (out, 0))

    def test_short_undrawn_stretch_goes_through_the_note_change_in_it(self):
        notes = [note(0, 1200, 60), note(1200, 3000, 64)]
        out, _ = tlq.settle_joints([line(0, 1000, 60.0), line(1400, 3000, 64.0)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(value_at(out, 1100), 60.0, delta=0.05)   # still the first note
        self.assertAlmostEqual(value_at(out, 1300), 64.0, delta=0.05)   # already the second
        middle = value_at(out, 1200)
        self.assertTrue(61.5 < middle < 63.0)                           # the step as TuneLab Q makes it
        self.assertLess(steepest(out), 100.0)

    def test_lines_a_little_sharp_keep_that_through_a_note_change(self):
        # A singer half a tone above the notes on both sides of a short undrawn stretch with a
        # note change in it: no dip to the notes' own pitch and back.
        notes = [note(0, 1200, 60), note(1200, 3000, 64)]
        out, _ = tlq.settle_joints([line(0, 1000, 60.9), line(1400, 3000, 64.9)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(value_at(out, 1100), 60.9, delta=0.1)
        self.assertAlmostEqual(value_at(out, 1300), 64.9, delta=0.1)
        ys = np.asarray(out[0][1::2])
        self.assertTrue(np.all(np.diff(ys) > -1e-6))                    # only upwards

    def test_long_undrawn_stretch_is_left_to_the_voice(self):
        notes = [note(0, 3000, 60)]
        lines = [line(0, 1000, 60.2), line(1000 + int(tlq.JOINT_GAP * TPS) + 10, 3000, 59.9)]
        out, changed = tlq.settle_joints(lines, notes, TPS)
        self.assertEqual((out, changed), (lines, 0))

    def test_silence_between_two_lines_is_not_drawn_through(self):
        notes = [note(0, 1000, 60), note(1200, 3000, 60)]
        lines = [line(0, 990, 60.2), line(1210, 3000, 59.9)]
        out, _ = tlq.settle_joints(lines, notes, TPS)
        self.assertEqual(len(out), 2)
        self.assertLessEqual(out[0][-2], 1000.0)
        self.assertGreaterEqual(out[1][0], 1200.0)

    def test_undrawn_start_of_a_phrase_is_left_to_the_voice(self):
        notes = [note(0, 2000, 60)]
        lines = [line(300, 2000, 60.0)]
        self.assertEqual(tlq.settle_joints(lines, notes, TPS), (lines, 0))


class LinesThatMeet(unittest.TestCase):
    """Two lines with nothing between them - touching or overlapping - have nothing to draw through."""

    def check(self, lines):
        notes = [note(0, 3000, 60)]
        out, _ = tlq.settle_joints([list(l) for l in lines], notes, TPS)
        for l in out:
            self.assertTrue(np.all(np.diff(l[0::2]) > 0), "ticks must increase")
        self.assertEqual(out, lines)                         # left exactly as they were
        return out

    def test_lines_touching_at_one_tick_stay_two(self):
        self.check([line(0, 1000, 61.5), line(1000, 2000, 60.0)])

    def test_overlapping_lines_stay_as_they_are(self):
        self.check([line(0, 1200, 61.5), line(1000, 2000, 60.0)])

    def test_lines_one_tick_apart_are_drawn_as_one(self):
        out, _ = tlq.settle_joints([line(0, 1000, 60.3), line(1001, 2000, 60.0)], [note(0, 3000, 60)], TPS)
        self.assertEqual(len(out), 1)
        self.assertTrue(np.all(np.diff(out[0][0::2]) > 0))


class OwnPitch(unittest.TestCase):
    """What TuneLab Q sings where no pitch is drawn (measured in renders)."""

    def test_notes_and_the_step_between_them(self):
        notes = [note(0, 1000, 60), note(1000, 2000, 64), note(2500, 3000, 67)]
        lead, lag = tlq.CHANGE_LEAD * TPS, tlq.CHANGE_LAG * TPS
        y = tlq.own_pitch(notes, [500, 1000 - lead, 1000, 1000 + lag, 1500, 2200, 2500, 2600], TPS)
        self.assertEqual(list(y[:2]), [60.0, 60.0])
        self.assertTrue(62.0 < y[2] < 62.6)                             # a little past half-way at the change
        self.assertEqual(list(y[3:5]), [64.0, 64.0])
        self.assertTrue(np.isnan(y[5]))                                 # silence
        self.assertEqual(list(y[6:]), [67.0, 67.0])                     # no step out of a silence

    def test_step_takes_no_more_than_half_a_note(self):
        notes = [note(0, 1000, 60), note(1000, 1060, 62), note(1060, 2000, 64)]
        self.assertEqual(float(tlq.own_pitch(notes, 1030, TPS)[0]), 62.0)
        steps = np.diff(tlq.own_pitch(notes, np.arange(900, 1200, 5.0), TPS))
        self.assertTrue(np.all(steps >= 0))

    def test_two_lines_close_together_become_one(self):
        notes = [note(0, 4000, 60)]
        out, changed = tlq.settle_joints([line(0, 1000, 60.0), line(1030, 4000, 60.1)], notes, TPS)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0][0], out[0][-2]), (0.0, 4000.0))

    def test_ticks_always_increase(self):
        rng = np.random.default_rng(1)
        notes, t = [], 0
        for _ in range(60):
            length = int(rng.integers(80, 900))
            notes.append(note(t, t + length, int(rng.integers(55, 72))))
            t += length + (0 if rng.random() < 0.7 else int(rng.integers(50, 400)))
        lines, x = [], 0
        while x < t - 400:
            length = int(rng.integers(60, 1500))
            level = float(rng.integers(50, 76))
            lines.append(line(x, x + length, lambda v, level=level: level + np.sin(v / 40.0)))
            x += length + int(rng.integers(10, 600))
        out, _ = tlq.settle_joints(lines, notes, TPS)
        previous_end = -1.0
        for l in out:
            xs = l[0::2]
            self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
            self.assertGreater(xs[0], previous_end)                     # lines never overlap
            previous_end = xs[-1]
        # A second pass finds (almost) nothing left to do.
        again, changed = tlq.settle_joints(out, notes, TPS)
        self.assertLessEqual(changed, max(2, len(out) // 10))

    def test_nothing_to_do(self):
        self.assertEqual(tlq.settle_joints([], [note(0, 100, 60)], TPS), ([], 0))
        self.assertEqual(tlq.settle_joints(None, [], TPS), ([], 0))


class Slurs(unittest.TestCase):
    def test_too_short_slur_joins_the_note_before_it(self):
        notes = [note(0, 400, 64, "hard"), note(400, 430, 73, "+~"), note(430, 800, 72, "+~")]
        self.assertEqual(tlq.join_short_slurs(notes, TPS), 1)
        self.assertEqual([(n["pos"], n["dur"], n["lyric"]) for n in notes],
                         [(0.0, 430.0, "hard"), (430.0, 370.0, "+~")])

    def test_words_and_long_slurs_stay(self):
        notes = [note(0, 400, 64, "a"), note(400, 430, 66, "of"), note(430, 800, 72, "+~")]
        self.assertEqual(tlq.join_short_slurs(notes, TPS), 0)
        self.assertEqual(len(notes), 3)


class TinyGaps(unittest.TestCase):
    """TuneLab Q asks "Normalize Notes?" on opening a file with gaps of under 30 ticks between notes."""

    def test_tiny_gap_is_closed(self):
        notes = [note(0, 400, 60, "one"), note(409, 800, 62, "two"), note(830, 900, 64, "three"),
                 note(931, 1000, 65, "four")]
        self.assertEqual(tlq.close_tiny_gaps(notes), 2)
        self.assertEqual([(n["pos"], n["dur"]) for n in notes],
                         [(0.0, 409.0), (409.0, 421.0), (830.0, 70.0), (931.0, 69.0)])    # 31 ticks: a rest

    def test_notes_that_touch_or_overlap_stay(self):
        notes = [note(0, 400, 60), note(400, 800, 62), note(790, 900, 64)]
        before = [dict(n) for n in notes]
        self.assertEqual(tlq.close_tiny_gaps(notes), 0)
        self.assertEqual(notes, before)

    def test_written_part_has_none(self):
        sung = [{"start": 1.0, "end": 1.5, "tone": 60, "lyric": "one"},
                {"start": 1.509, "end": 2.0, "tone": 62, "lyric": "two"},
                {"start": 2.2, "end": 2.6, "tone": 64, "lyric": "three"}]
        part = tlq._vocal_part(sung, 120.0, pitch=[line(960, 1440, 60.0), line(1450, 1920, 62.0)])
        notes = part["notes"]
        self.assertEqual([b["pos"] - (a["pos"] + a["dur"]) for a, b in zip(notes, notes[1:])], [0.0, 192.0])
        self.assertEqual(len(part["pitch"]), 1)                    # sung straight on: one line through it
        self.assertEqual((part["pitch"][0][0], part["pitch"][0][-2]), (960.0, 1920.0))


class Projects(unittest.TestCase):
    def sung(self):
        return [{"start": 1.0, "end": 1.5, "tone": 60, "lyric": "hello[hh ax l ow]"},
                {"start": 1.5, "end": 2.0, "tone": 62, "lyric": "+"},
                {"start": 2.6, "end": 2.8, "tone": 60, "lyric": "AP", "breath": True},
                {"start": 3.0, "end": 4.0, "tone": 64, "lyric": "world"}]

    def test_write_and_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "song.tlpx"
            midi = np.full(400, np.nan)
            frame = 256 / 22050
            midi[int(1.0 / frame):int(2.0 / frame)] = 60.3
            midi[int(3.0 / frame):int(4.0 / frame)] = 64.1
            pitch = tlq.pitch_lines(self.sung(), midi, frame, TPS)
            self.assertTrue(tlq.write_tlpx(self.sung(), path, 120.0, voice_id="SomeVoice", pitch=pitch, steps=20))
            project = tlq.read_tlpx(path)
            part = project["tracks"][0]["parts"][0]
            self.assertEqual([n["lyric"] for n in part["notes"]], ["hello", "+", "world"])   # no hint, no breath
            self.assertEqual(part["voice"], {"type": "DiffSinger", "id": "SomeVoice"})
            self.assertEqual(part["properties"], {"Steps": 20.0})
            self.assertTrue(part["pitchManualMode"])
            self.assertEqual(len(part["pitch"]), 2)
            self.assertEqual(project["exportConfig"]["sampleRate"], tlq.EXPORT_SAMPLE_RATE)
            self.assertEqual(project["exportConfig"]["exportPath"], "")             # set when it is opened

    def test_repair(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.tlpx"
            part = {"type": "midi", "name": "Vocal", "pos": 0.0, "dur": 8000.0, "gain": 0.0, "pitchManualMode": True,
                    "voice": {"type": "DiffSinger", "id": "V"}, "properties": {},
                    "notes": [note(0, 2000, 61, "man[m ae n]"), note(2100, 2300, 60, "AP")],
                    "pitch": [line(900, 1035, 54.0)], "vibratos": [], "automations": {}}
            project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}], "tracks": [tlq._track("Cover vocal", "Blue", [part])],
                       "exportConfig": {"sampleRate": 44100, "bitDepth": 24}}
            path.write_bytes(tlq.cbor(project))

            self.assertEqual(tlq.repair_project(path, dry_run=True),
                             {"hints": 1, "breaths": 1, "slurs": 0, "gaps": 0, "joints": 1})
            self.assertFalse((Path(folder) / "backup").exists())               # a dry run writes nothing
            self.assertEqual(tlq.read_tlpx(path), project)

            done = tlq.repair_project(path)
            self.assertEqual(done, {"hints": 1, "breaths": 1, "slurs": 0, "gaps": 0, "joints": 1})
            fixed = tlq.read_tlpx(path)["tracks"][0]["parts"][0]
            self.assertEqual([n["lyric"] for n in fixed["notes"]], ["man"])
            self.assertEqual(fixed["pitch"], [])
            backups = list((Path(folder) / "backup").glob("old *.tlpx"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(tlq.read_tlpx(backups[0]), project)                # the original is kept
            self.assertEqual(tlq.repair_project(path), {"hints": 0, "breaths": 0, "slurs": 0, "gaps": 0, "joints": 0})

            self.assertTrue(tlq.set_export_format(path))
            self.assertFalse(tlq.set_export_format(path))
            self.assertEqual(tlq.read_tlpx(path)["exportConfig"]["bitDepth"], tlq.EXPORT_BIT_DEPTH)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["backup", "old.tlpx"])   # nothing left over

    def test_repair_closes_tiny_gaps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.tlpx"
            part = {"type": "midi", "name": "Vocal", "pos": 0.0, "dur": 8000.0, "gain": 0.0, "pitchManualMode": False,
                    "voice": {"type": "DiffSinger", "id": "V"}, "properties": {},
                    "notes": [note(0, 400, 60, "one"), note(409, 800, 62, "two"), note(1000, 1400, 64, "three")],
                    "pitch": [], "vibratos": [], "automations": {}}
            path.write_bytes(tlq.cbor({"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}],
                                       "tracks": [tlq._track("Cover vocal", "Blue", [part])]}))
            self.assertEqual(tlq.repair_project(path)["gaps"], 1)
            notes = tlq.read_tlpx(path)["tracks"][0]["parts"][0]["notes"]
            self.assertEqual([(n["pos"], n["dur"]) for n in notes], [(0.0, 409.0), (409.0, 391.0), (1000.0, 400.0)])
            self.assertEqual(tlq.repair_project(path)["gaps"], 0)

    def test_not_a_project(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, content in (("empty.tlpx", b""), ("text.tlpx", b"this is not a project"), ("cut.tlpx", b"\xa2\x61"),
                                  ("number.tlpx", tlq.cbor(5))):
                path = Path(folder) / name
                path.write_bytes(content)
                with self.assertRaises(ValueError, msg=name):
                    tlq.read_tlpx(path)

    def test_repair_tool_goes_on_after_a_file_it_cannot_read(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as folder:
            bad, good = Path(folder) / "bad.tlpx", Path(folder) / "good.tlpx"
            bad.write_bytes(b"not a project")
            part = {"type": "midi", "name": "Vocal", "pos": 0.0, "dur": 8000.0, "notes": [note(0, 2000, 61, "man[m ae n]")],
                    "pitch": []}
            good.write_bytes(tlq.cbor({"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}],
                                       "tracks": [tlq._track("Cover vocal", "Blue", [part])]}))
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                code = tlq.main([str(bad), str(Path(folder) / "missing.tlpx"), str(good)])
            self.assertEqual(code, 1)
            self.assertIn("bad.tlpx: not repaired", said.getvalue())
            self.assertIn("missing.tlpx: not repaired", said.getvalue())
            self.assertEqual(tlq.read_tlpx(good)["tracks"][0]["parts"][0]["notes"][0]["lyric"], "man")
            self.assertEqual(bad.read_bytes(), b"not a project")

    def test_project_follows_its_folder(self):
        with tempfile.TemporaryDirectory() as root:
            old, new = Path(root).resolve() / "covers" / "A - B", Path(root).resolve() / "moved" / "A - B"
            new.mkdir(parents=True)
            (new / "separated").mkdir()
            (new / "separated" / "no_vocals.wav").write_bytes(b"x")
            elsewhere = Path(root).resolve() / "my instrumental.wav"

            def audio(path):
                return tlq._track("Audio", "Green", [{"type": "audio", "name": Path(path).name, "pos": 0.0,
                                                      "dur": 100.0, "gain": 0.0, "path": str(path)}])
            project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}],
                       "tracks": [audio(old / "separated" / "no_vocals.wav"), audio(old / "gone.wav"), audio(elsewhere)],
                       "exportConfig": {"exportPath": str(old / "Export"), "fileName": "A - B_vocal"}}
            path = new / "A - B.tlpx"
            tlq.write_project(path, project)
            import os
            os.utime(path, (1_600_000_000, 1_600_000_000))

            self.assertTrue(tlq.follow_folder(path))
            now = tlq.read_tlpx(path)
            self.assertEqual(now["exportConfig"]["exportPath"], str(new / "Export"))
            paths = [t["parts"][0]["path"] for t in now["tracks"]]
            self.assertEqual(paths, [str(new / "separated" / "no_vocals.wav"),      # found in the new folder
                                     str(old / "gone.wav"),                         # not there: left as it was
                                     str(elsewhere)])                               # kept somewhere else
            self.assertEqual(path.stat().st_mtime, 1_600_000_000)                   # (render_covers goes by this time)
            self.assertFalse(tlq.follow_folder(path))                               # now it is at home

            # An export folder the user chose is theirs.
            now["exportConfig"]["exportPath"] = str(Path(root).resolve() / "renders")
            tlq.write_project(path, now)
            self.assertFalse(tlq.follow_folder(path))

    def test_audio_paths_as_tunelab_saves_them_are_written_out_in_full(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root).resolve() / "A - B"
            stem = folder / "separated" / "htdemucs" / "no_vocals.wav"
            stem.parent.mkdir(parents=True)
            stem.write_bytes(b"x")

            def audio(path):
                return tlq._track("Audio", "Green", [{"type": "audio", "name": "audio", "pos": 0.0, "dur": 100.0,
                                                      "gain": 0.0, "path": path}])
            # TuneLab Q counts from the project file, as if that were a folder.
            saved = ["..\\separated\\htdemucs\\no_vocals.wav", "../separated/htdemucs/no_vocals.wav",
                     "separated/htdemucs/no_vocals.wav", "..\\separated\\gone.wav"]
            project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}], "tracks": [audio(p) for p in saved],
                       "exportConfig": {"exportPath": str(folder / "Export"), "fileName": "A - B_vocal"}}
            path = folder / "A - B.tlpx"
            tlq.write_project(path, project)
            import os
            os.utime(path, (1_600_000_000, 1_600_000_000))

            self.assertTrue(tlq.follow_folder(path))
            now = tlq.read_tlpx(path)
            self.assertEqual([t["parts"][0]["path"] for t in now["tracks"]],
                             [str(stem), str(stem), str(stem), saved[3]])           # not there: left as it was
            self.assertEqual(now["exportConfig"], project["exportConfig"])
            self.assertEqual(path.stat().st_mtime, 1_600_000_000)
            self.assertFalse(tlq.follow_folder(path))

    # -- no folder of this PC stays in a project -------------------------------------------

    @staticmethod
    def texts(value):
        """Every text in a project."""
        if isinstance(value, dict):
            return [t for k, v in value.items() for t in [str(k)] + Projects.texts(v)]
        if isinstance(value, (list, tuple)):
            return [t for v in value for t in Projects.texts(v)]
        return [value] if isinstance(value, str) else []

    def assertNamesNoFolderOf(self, project, root):
        for text in self.texts(project):
            self.assertNotIn(str(root).lower(), text.lower())
            self.assertFalse(tlq._is_full_path(text), text)

    def test_a_new_project_names_no_folder_of_this_pc(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            folder = root / "A - B"
            (folder / "separated").mkdir(parents=True)
            import soundfile as sf
            for wav in (folder / "separated" / "no_vocals.wav", root / "vocals.wav"):
                sf.write(str(wav), np.zeros(2205, dtype=np.float32), 22050)
            path = folder / "A - B.tlpx"
            self.assertTrue(tlq.write_tlpx(self.sung(), path, 120.0, voice_id="SomeVoice", audio_tracks=[
                ("Instrumental", folder / "separated" / "no_vocals.wav", 0.0, False),
                ("Original vocals", root / "vocals.wav", 0.0, True)]))
            project = tlq.read_tlpx(path)
            self.assertNamesNoFolderOf(project, root)
            self.assertEqual([t["parts"][0]["path"] for t in project["tracks"][1:]],
                             [os.path.join("..", "separated", "no_vocals.wav"), os.path.join("..", "..", "vocals.wav")])

            # Opened through make_cover it gets the full paths TuneLab Q needs ...
            self.assertTrue(tlq.follow_folder(path))
            opened = tlq.read_tlpx(path)
            self.assertEqual(opened["exportConfig"]["exportPath"], str(folder / "Export"))
            self.assertEqual([t["parts"][0]["path"] for t in opened["tracks"][1:]],
                             [str(folder / "separated" / "no_vocals.wav"), str(root / "vocals.wav")])
            # ... and loses them again once its export is in.
            os.utime(path, (1_600_000_000, 1_600_000_000))
            self.assertTrue(tlq.forget_folder(path))
            self.assertEqual(tlq.read_tlpx(path), project)
            self.assertEqual(path.stat().st_mtime, 1_600_000_000)                   # (render_covers goes by this time)
            self.assertFalse(tlq.forget_folder(path))

    def test_forget_folder_takes_out_an_export_folder_the_user_chose_too(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            path = root / "A - B" / "A - B.tlpx"
            path.parent.mkdir()
            project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}], "tracks": [],
                       "exportConfig": {"exportPath": str(root / "renders"), "fileName": "A - B_vocal"}}
            tlq.write_project(path, project)
            self.assertTrue(tlq.forget_folder(path))                    # TuneLab Q stored it in full: it names folders
            self.assertEqual(tlq.read_tlpx(path)["exportConfig"], {"exportPath": "", "fileName": "A - B_vocal"})
            self.assertTrue(tlq.follow_folder(path))                    # opened again: next to the project
            self.assertEqual(tlq.read_tlpx(path)["exportConfig"]["exportPath"], str(path.parent / "Export"))

    def test_share_copy(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            folder = root / "A - B"

            def audio(path):
                return tlq._track("Audio", "Green", [{"type": "audio", "name": "audio", "pos": 0.0, "dur": 100.0,
                                                      "gain": 0.0, "path": path}])
            # As TuneLab Q saves a project: audio files named from the project, the export folder in full -
            # here one the user chose - and as make_cover leaves one it has open: everything in full.
            paths = ["..\\separated\\no_vocals.wav", "..\\..\\elsewhere\\vocals.wav",
                     str(folder / "instrumental.wav"), str(root / "elsewhere" / "song.wav")]
            project = {"version": 0, "tempos": [{"pos": 0.0, "bpm": 120.0}], "tracks": [audio(p) for p in paths],
                       "exportConfig": {"exportPath": str(root / "Downloads"), "fileName": "A - B", "sampleRate": 96000}}
            path = folder / "A - B.tlpx"
            folder.mkdir()
            tlq.write_project(path, project)

            copy, taken = tlq.share_copy(path)
            self.assertEqual(copy, folder / "A - B (to share).tlpx")
            self.assertEqual(taken, ["the export folder", "the folder of 3 audio files"])
            shared = tlq.read_tlpx(copy)
            self.assertNamesNoFolderOf(shared, root)
            self.assertEqual(shared["exportConfig"], {"exportPath": "", "fileName": "A - B", "sampleRate": 96000})
            self.assertEqual([t["parts"][0]["path"] for t in shared["tracks"]],
                             ["..\\separated\\no_vocals.wav", "vocals.wav",                 # outside: the name only
                              os.path.join("..", "instrumental.wav"), "song.wav"])
            self.assertEqual(tlq.read_tlpx(path), project)                                  # the project itself: as it was
            self.assertEqual(tlq.main(["--share", str(path)]), 0)


if __name__ == "__main__":
    unittest.main()
