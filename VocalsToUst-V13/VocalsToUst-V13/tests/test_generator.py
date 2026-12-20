"""Tests for the generator's file handling (skipped where librosa is not installed, as on the test server).

    python -m unittest discover -s tests
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
HAVE = importlib.util.find_spec("librosa") is not None
if HAVE:
    import diffsingerGenbasedoffvocals as gen  # noqa: E402


@unittest.skipUnless(HAVE, "needs librosa")
class Caches(unittest.TestCase):
    @staticmethod
    def arrays(file):
        with open(file, "rb") as handle, np.load(handle) as data:
            return data["f0"], data["voiced"]

    def test_write_and_read(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "song.pitch.0123.npz"
            self.assertIsNone(gen.read_cache(cache, self.arrays))                  # none yet
            f0, voiced = np.array([220.0, np.nan, 440.0]), np.array([True, False, True])
            gen.write_cache(cache, lambda file: np.savez_compressed(file, f0=f0, voiced=voiced))
            got = gen.read_cache(cache, self.arrays)
            np.testing.assert_array_equal(got[0], f0)
            np.testing.assert_array_equal(got[1], voiced)
            self.assertEqual([p.name for p in Path(folder).iterdir()], [cache.name])    # nothing left over

    def test_file_cut_short_counts_as_none(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "song.pitch.0123.npz"
            gen.write_cache(cache, lambda file: np.savez_compressed(file, f0=np.zeros(5000), voiced=np.ones(5000, bool)))
            whole = cache.read_bytes()
            for cut in (0, 10, len(whole) // 2):
                cache.write_bytes(whole[:cut])
                self.assertIsNone(gen.read_cache(cache, self.arrays), cut)
            text = Path(folder) / "song.whisper.0123.json"
            text.write_text('{"language": "en", "words": [{"start": 0.0, "en', encoding="utf-8")
            self.assertIsNone(gen.read_cache(text, lambda file: json.loads(file.read_text(encoding="utf-8"))))

    def test_writing_that_fails_leaves_the_old_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "song.whisper.0123.json"
            cache.write_text('{"words": []}', encoding="utf-8")

            def fail(file):
                file.write_text("half", encoding="utf-8")
                raise OSError("disk full")
            gen.write_cache(cache, fail)
            self.assertEqual(cache.read_text(encoding="utf-8"), '{"words": []}')
            self.assertEqual([p.name for p in Path(folder).iterdir()], [cache.name])


@unittest.skipUnless(HAVE, "needs librosa")
class Lyrics(unittest.TestCase):
    def test_lyrics_file_saved_as_ansi_or_utf16(self):
        text = "Voilà, it’s a café\nla la la"
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "lyrics.txt"
                path.write_bytes(text.encode(encoding))
                self.assertEqual(gen.read_text_file(path), text, encoding)


@unittest.skipUnless(HAVE, "needs librosa")
class Words(unittest.TestCase):
    def test_censored_word_is_sung_as_the_word(self):
        for written, sung in (("f*ck", "fuck"), ("motherf**king", "motherfucking"), ("sh*t,", "shit"), ("A**", "Ass"),
                              ("F*CK", "FUCK"), ("b****", "bitch"), ("g*dd*mn", "goddamn")):
            self.assertEqual(gen.clean_lyric(written), sung)

    def test_stutter_is_one_word_per_sung_piece(self):
        for written, sung in (("I-I-I-I", ["I", "I", "I", "I"]), ("(I-I-I'm", ["I", "I", "I'm"]),
                              ("no-no-no,", ["no", "no", "no"]), ("b-b-baby", ["b-b-baby"]), ("oh-h", ["oh-h"]),
                              ("self-made", ["self-made"])):
            self.assertEqual(gen.lyric_words(written), sung)
        words = gen.clean_words([{"start": 1.0, "end": 2.0, "text": "I-I-I-I"}])
        self.assertEqual([w["text"] for w in words], ["I"] * 4)
        self.assertEqual([round(w["start"], 2) for w in words], [1.0, 1.25, 1.5, 1.75])

    def test_any_other_star_is_dropped(self):
        for written, sung in (("word*", "word"), ("**Chorus**", "Chorus"), ("M*A*S*H", "MASH"), ("****", "")):
            self.assertEqual(gen.clean_lyric(written), sung)

    def test_drawn_out_word(self):
        known = dict.fromkeys(("oh", "ohh", "so", "soo", "good", "god", "no", "hello", "love"), [])
        for written, sung in (("ohhh", "ohh"), ("sooo", "so"), ("goood", "good"), ("nooooo", "no"), ("hellooo", "hello"),
                              ("looove", "love"), ("zzz", None), ("good", None)):
            self.assertEqual(gen.not_drawn_out(written, known), sung, written)
        with mock.patch.object(gen, "_CMU", known):
            self.assertEqual([gen.respell(w) for w in ("Ohhh", "oh", "Nooo!", "xyzzzy")], ["Ohh", "oh", "Nooo!", "xyzzzy"])


@unittest.skipUnless(HAVE, "needs librosa")
class Captions(unittest.TestCase):
    @staticmethod
    def placed(heard, line):
        """The words of one caption line (shown 9.5 - 15.0 s), given the words Whisper heard."""
        with contextlib.redirect_stdout(io.StringIO()):
            return gen.align_cued_lyrics([{"text": t, "start": a, "end": b} for t, a, b in heard], [(9.5, 15.0, line)])

    def test_words_whisper_missed_begin_soon_after_the_one_it_heard(self):
        # Whisper stretched "hello" over the two words it missed: they are not sung after its end.
        words = self.placed([("hello", 10.0, 14.0)], ["hello", "big", "world"])
        self.assertEqual([w["matched"] for w in words], [True, False, False])
        self.assertEqual(words[1]["window"], (10.0 + gen.HEARD_LENGTH, 15.5))
        self.assertEqual(words[1]["window"], words[2]["window"])
        self.assertEqual(words[1]["start"], 10.0 + gen.HEARD_LENGTH)
        # A short word ends where Whisper says it does.
        words = self.placed([("hello", 10.0, 10.2)], ["hello", "big", "world"])
        self.assertEqual(words[1]["window"], (10.2, 15.5))
        self.assertTrue(all(w["limits"] == (9.0, 16.5) for w in words))

    def test_words_of_a_line_that_repeats_itself_go_to_the_repeat_whisper_heard(self):
        line = ["Ooh", "ah", "ooh", "ah", "ah", "ah"]
        # Whisper spelled the first "ooh" and "ah" its own way: the two it got right are the second pair,
        # and the first pair is sung before them (not crammed in after, with the line's start left empty).
        words = self.placed([("oh", 10.0, 10.8), ("oh", 10.8, 11.5), ("ooh", 11.5, 12.1), ("ah", 12.1, 12.3)], line)
        self.assertEqual([w["matched"] for w in words], [False, False, True, True, False, False])
        self.assertEqual((words[2]["start"], words[3]["start"]), (11.5, 12.1))
        self.assertEqual(words[0]["window"], (9.0, 11.5))
        # Heard from the line's start, they are its first words.
        words = self.placed([("ooh", 10.0, 10.8), ("ah", 10.8, 11.5)], line)
        self.assertEqual([w["matched"] for w in words], [True, True, False, False, False, False])
        # Something heard before them that is like no word standing there says nothing.
        words = self.placed([("well", 10.0, 10.8), ("ooh", 11.5, 12.1), ("ah", 12.1, 12.3)], line)
        self.assertEqual([w["matched"] for w in words], [True, True, False, False, False, False])
        # A sixth sound heard between the fourth and fifth word does not make the fifth the sixth.
        words = self.placed([("ooh", 10.0, 10.5), ("ah", 10.5, 11.0), ("ooh", 11.0, 11.5), ("ah", 11.5, 12.0),
                             ("ooh", 12.0, 12.1), ("ah", 12.1, 12.6)], line)
        self.assertEqual([w["matched"] for w in words], [True, True, True, True, True, False])

    def test_place_of_repeated_words(self):
        line = ["ooh", "ah", "ooh", "ah", "ah", "ah"]
        self.assertEqual(gen.repeat_place(line, 0, 2, ["oh", "oh"]), 2)
        self.assertEqual(gen.repeat_place(line, 0, 2, []), 0)
        self.assertEqual(gen.repeat_place(line, 0, 2, ["yeah", "well"]), 0)
        self.assertEqual(gen.repeat_place(line, 4, 1, ["ooh"], first=4), 4)        # "ooh" is not like the "ah" standing there
        self.assertEqual(gen.repeat_place(line, 4, 1, ["aah"], first=4), 5)
        self.assertEqual(gen.repeat_place(line, 0, 2, ["oh", "oh"], limit=3), 0)   # the words matched after them are in the way
        self.assertEqual(gen.repeat_place(["my", "creep", "my", "creep"], 1, 1, [], first=1), 1)


@unittest.skipUnless(HAVE, "needs librosa")
class Notes(unittest.TestCase):
    def test_gaps_too_short_to_be_rests_are_closed(self):
        notes = [{"start": 1.0, "end": 1.5}, {"start": 1.509, "end": 2.0}, {"start": 2.031, "end": 2.5},
                 {"start": 2.533, "end": 3.0}, {"start": 3.01, "end": 3.2, "breath": True}]
        self.assertEqual(gen.close_tiny_gaps(notes, 960.0), 2)
        self.assertEqual([n["end"] for n in notes], [1.509, 2.031, 2.5, 3.0, 3.2])     # 32 ticks stay; so does a breath

    def test_slur_too_short_to_be_sung_joins_the_note_before_it(self):
        def note(start, end, lyric):
            return {"start": start, "end": end, "tone": 60, "lyric": lyric}
        notes = [note(1.0, 1.4, "ya"), note(1.4, 1.444, "+~"), note(1.444, 1.48, "+~"), note(1.48, 1.9, "+~"),
                 note(2.5, 2.54, "+~"), note(3.0, 3.04, "of")]
        self.assertEqual(gen.join_short_slurs(notes, 960.0), 2)
        self.assertEqual([(n["start"], n["end"], n["lyric"]) for n in notes],
                         [(1.0, 1.48, "ya"), (1.48, 1.9, "+~"),            # a slur long enough to sing stays
                          (2.5, 2.54, "+~"), (3.0, 3.04, "of")])            # so do one after a rest, and a word
        import tunelab_project as tlq
        self.assertEqual(gen.MIN_NOTE, tlq.SHORT_SLUR)                      # the project writer joins the same ones
        self.assertEqual(gen.TINY_GAP_TICKS, tlq.TINY_GAP)


@unittest.skipUnless(HAVE, "needs librosa")
class WordEnds(unittest.TestCase):
    def notes(self, sung, first_word_ends, second_word_leads):
        """Notes of two words, with pitch over the `sung` (start, end) stretches only."""
        midi = np.full(int(4.0 / gen.FRAME_SEC), np.nan)
        for a, b in sung:
            midi[int(round(a / gen.FRAME_SEC)):int(round(b / gen.FRAME_SEC))] = 60.0
        words = [{"text": "doctor", "phones": "D AA K T ER".split(), "syllables": [1.0, 1.2], "first": 1.0,
                  "end": first_word_ends},
                 {"text": "call", "phones": "K AO L".split(), "syllables": [sung[1][0]], "first": second_word_leads,
                  "end": sung[1][1]}]
        released = gen.release_word_ends(words, midi, np.zeros(len(midi)))
        return released, [(round(n["start"], 2), round(n["end"], 2), n["lyric"]) for n in gen.build_notes(words, midi)]

    def test_last_note_is_not_held_through_a_rest(self):
        # Half a second without singing between the words. The aligner gave it to the first word ...
        released, notes = self.notes([(1.0, 1.5), (2.0, 2.5)], first_word_ends=2.0, second_word_leads=2.0)
        self.assertEqual((released, notes), (1, [(1.0, 1.2, "doctor"), (1.2, 1.6, "+"), (2.0, 2.5, "call")]))
        # ... or to the first consonant of the second, which the "+" would run into.
        released, notes = self.notes([(1.0, 1.5), (2.0, 2.5)], first_word_ends=1.55, second_word_leads=1.55)
        self.assertEqual((released, notes), (1, [(1.0, 1.2, "doctor"), (1.2, 1.6, "+"), (2.0, 2.5, "call")]))

    def test_consonants_between_two_words_are_no_rest(self):
        released, notes = self.notes([(1.0, 1.5), (1.8, 2.3)], first_word_ends=1.55, second_word_leads=1.55)
        self.assertEqual((released, notes), (0, [(1.0, 1.2, "doctor"), (1.2, 1.8, "+"), (1.8, 2.3, "call")]))


@unittest.skipUnless(HAVE, "needs librosa")
class Alignment(unittest.TestCase):
    VOCAB = {name: k for k, name in enumerate(["[SIL]", "[UNK]", "AA", "IY", "OW", "M", "T", "S"])}

    def heard(self, *pieces):
        """Phoneme probabilities for audio in which the model hears these (phone, seconds, probability) in turn."""
        rows = []
        for phone, seconds, p in pieces:
            row = np.full(len(self.VOCAB), (1.0 - p) / (len(self.VOCAB) - 1), dtype=np.float32)
            row[self.VOCAB[phone]] = p
            rows += [row] * int(round(seconds / gen.ALIGN_FRAME))
        return np.array(rows)

    @staticmethod
    def word(phones, start, end, **more):
        return dict({"phones": phones.split(), "start": start, "end": end}, **more)

    def test_word_is_found_where_it_is_sung(self):
        post = self.heard(("M", 0.1, 0.9), ("AA", 0.5, 0.9), ("T", 0.1, 0.9), ("IY", 0.5, 0.9))
        words = [self.word("M AA", 0.0, 0.5), self.word("T IY", 0.5, 1.2)]         # Whisper: a little off
        spans, fit = gen.forced_align(post, self.VOCAB, words)
        self.assertEqual([round(s, 2) for s, _ in spans[0] + spans[1]], [0.0, 0.1, 0.6, 0.7])
        self.assertGreater(min(fit), 0.8)
        # A word can be told between which two moments it starts, whatever the audio says.
        words[1]["start_within"] = (0.9, 1.0)
        spans, fit = gen.forced_align(post, self.VOCAB, words)
        self.assertTrue(0.9 <= spans[1][0][0] <= 1.0, spans[1])
        words[1]["start_within"] = (0.2, 0.3)
        spans, fit = gen.forced_align(post, self.VOCAB, words)
        self.assertTrue(0.2 <= spans[1][0][0] <= 0.3, spans[1])
        words[1]["start_within"] = (5.0, 6.0)                                      # nowhere in this audio
        self.assertIsNone(gen.forced_align(post, self.VOCAB, words))

    def test_running_on_can_be_made_to_cost(self):
        # One long "oh": nothing in the audio says where "so" ends and "oh" begins.
        post = self.heard(("S", 0.1, 0.9), ("OW", 1.4, 0.9))
        words = [self.word("S OW", 0.0, 0.5), self.word("OW", 0.5, 1.5)]
        spans, _ = gen.forced_align(post, self.VOCAB, words, pull=(0.1, 1.0))
        self.assertTrue(0.4 <= spans[1][0][0] <= 0.62, spans[1])                    # within 0.1 s of where it was heard

    def test_words_that_sound_alike_start_where_whisper_heard_them(self):
        # "ah ah ah" on one held vowel: nothing in the audio says where one ends and the next begins.
        post = self.heard(("AA", 1.2, 0.9))
        words = [self.word("AA", 0.0, 0.4), self.word("AA", 0.4, 0.8), self.word("AA", 0.8, 1.2)]
        spans, _ = gen.forced_align(post, self.VOCAB, words)
        self.assertEqual([round(s[0][0], 2) for s in spans], [0.0, 0.4, 0.8])
        with mock.patch.object(gen, "UNHEARD_PULL", 0.0):                           # by itself: as early as they may
            spans, _ = gen.forced_align(post, self.VOCAB, words)
        self.assertEqual([round(s[0][0], 2) for s in spans], [0.0, 0.06, 0.45])
        # A word that is heard earlier than Whisper said starts where it is heard.
        post = self.heard(("AA", 0.2, 0.9), ("IY", 1.0, 0.9))
        words = [self.word("AA", 0.0, 0.4), self.word("IY", 0.4, 1.2)]
        spans, _ = gen.forced_align(post, self.VOCAB, words)
        self.assertEqual([round(s[0][0], 2) for s in spans], [0.0, 0.2])

    def test_loud_singing_the_model_calls_silence(self):
        post = self.heard(("[SIL]", 0.3, 0.9))
        on, off = np.ones(len(post), dtype=bool), np.zeros(len(post), dtype=bool)
        sil, vowel, consonant = self.VOCAB["[SIL]"], self.VOCAB["AA"], self.VOCAB["M"]
        _, logp = gen.phoneme_scores(post, self.VOCAB, (on, on, off))               # loud and pitched
        self.assertAlmostEqual(float(logp[0, vowel]), float(np.log(0.5)), places=5)     # a vowel held ...
        self.assertAlmostEqual(float(logp[0, sil]), gen.WORDLESS_LOGP, places=5)        # ... or no word at all
        self.assertLess(float(logp[0, consonant]), gen.WORDLESS_LOGP)
        _, logp = gen.phoneme_scores(post, self.VOCAB, (on, off, off))              # loud, no pitch: not silence
        self.assertLess(float(logp[0, sil]), float(logp[0, consonant]))
        _, logp = gen.phoneme_scores(post, self.VOCAB, (off, off, on))              # nothing there: no phoneme
        self.assertGreater(float(logp[0, sil]), float(logp[0, vowel]) + 4.0)

    def pushed(self, post, whisper_end=1.2, fit=0.02):
        """"so me tea", with "so" run on over the place of "me", which is crammed in late."""
        words = [self.word("S OW", 0.0, 0.6), self.word("M IY", 0.6, whisper_end), self.word("T IY", 1.3, 1.9)]
        spans = [[(0.0, 0.1), (0.1, 1.2)], [(1.2, 1.22), (1.22, 1.28)], [(1.3, 1.4), (1.4, 1.9)]]
        confidence = [0.5, fit, 0.9]
        was = [list(s) for s in spans]
        moved = gen.put_back_pushed_words(words, spans, confidence, post, self.VOCAB, None)
        return moved, spans, was, confidence

    SUNG = (("S", 0.1, 0.9), ("OW", 0.5, 0.9), ("M", 0.1, 0.7), ("IY", 0.5, 0.7), ("[SIL]", 0.1, 0.9),
            ("T", 0.1, 0.9), ("IY", 0.5, 0.9))

    def test_word_pushed_late_is_put_back_where_whisper_heard_it(self):
        moved, spans, was, confidence = self.pushed(self.heard(*self.SUNG))
        self.assertEqual(moved, 1)
        self.assertEqual(spans[0][0], was[0][0])                                    # "so" starts where it did ...
        self.assertAlmostEqual(spans[0][-1][1], 0.6, delta=0.03)                    # ... and ends where "me" begins
        self.assertAlmostEqual(spans[1][0][0], 0.6, delta=0.03)
        self.assertAlmostEqual(spans[1][1][0], 0.7, delta=0.03)                     # its vowel
        self.assertEqual(spans[2], was[2])
        self.assertGreater(confidence[1], 0.5)

    def test_word_left_where_it_is(self):
        post = self.heard(*self.SUNG)
        for why, kwargs in (("it fits the audio where it is", {"fit": 0.4}),
                            ("it starts inside the time Whisper gives it: Whisper heard it early", {"whisper_end": 1.9})):
            moved, spans, was, _ = self.pushed(post, **kwargs)
            self.assertEqual((moved, spans), (0, was), why)
        # Nothing like it where Whisper heard it (and something like it where it is): Whisper was wrong.
        post = self.heard(("S", 0.1, 0.9), ("OW", 0.5, 0.9), ("T", 0.6, 0.9), ("M", 0.02, 0.5), ("IY", 0.06, 0.5),
                          ("[SIL]", 0.02, 0.9), ("T", 0.1, 0.9), ("IY", 0.5, 0.9))
        moved, spans, was, _ = self.pushed(post, fit=0.2)
        self.assertEqual((moved, spans), (0, was))

    def test_word_whisper_missed_is_put_back_with_the_pushed_one(self):
        # "so me tea": Whisper heard "so" and "tea". "so" ran on over both; "me", which has no time of its own,
        # stands where "tea" belongs - so "tea" cannot go back unless "me" does.
        post = self.heard(("S", 0.1, 0.9), ("OW", 0.5, 0.9), ("M", 0.1, 0.9), ("IY", 0.2, 0.9), ("T", 0.1, 0.9),
                          ("IY", 0.5, 0.9), ("[SIL]", 0.1, 0.9), ("AA", 0.4, 0.9))
        words = [self.word("S OW", 0.0, 0.6), self.word("M IY", 0.6, 0.9, matched=False, window=(0.5, 0.9)),
                 self.word("T IY", 0.9, 1.4), self.word("AA", 1.6, 2.0)]
        spans = [[(0.0, 0.1), (0.1, 1.4)], [(1.4, 1.42), (1.42, 1.48)], [(1.48, 1.5), (1.5, 1.6)], [(1.6, 2.0)]]
        confidence = [0.5, 0.02, 0.05, 0.9]
        self.assertEqual(gen.put_back_pushed_words(words, spans, confidence, post, self.VOCAB, None), 2)
        self.assertEqual(spans[0][0][0], 0.0)
        self.assertAlmostEqual(spans[1][0][0], 0.6, delta=0.03)                     # "me", where it is sung ...
        self.assertAlmostEqual(spans[2][0][0], 0.9, delta=0.03)                     # ... and "tea" after it
        self.assertEqual(spans[3], [(1.6, 2.0)])
        self.assertGreater(min(confidence), 0.5)
        # Whisper's time for "tea" covers the "me" it missed: "tea" may start anywhere in it.
        words[2]["start"] = 0.5
        spans = [[(0.0, 0.1), (0.1, 1.4)], [(1.4, 1.42), (1.42, 1.48)], [(1.48, 1.5), (1.5, 1.6)], [(1.6, 2.0)]]
        confidence = [0.5, 0.02, 0.05, 0.9]
        self.assertEqual(gen.put_back_pushed_words(words, spans, confidence, post, self.VOCAB, None), 2)
        self.assertAlmostEqual(spans[1][0][0], 0.6, delta=0.03)
        self.assertAlmostEqual(spans[2][0][0], 0.9, delta=0.03)

    def test_word_put_back_need_not_last_until_a_late_next_word(self):
        # "so me ... tea": a loud breath before "tea", which starts late inside the long time Whisper gives it.
        # Put back, "me" would have to last through that breath, and fit the audio worse than squeezed into it.
        post = self.heard(("S", 0.1, 0.9), ("OW", 0.5, 0.9), ("M", 0.1, 0.3), ("IY", 0.3, 0.3), ("[SIL]", 0.6, 0.9),
                          ("T", 0.1, 0.9), ("IY", 0.5, 0.9))
        on, off = np.ones(len(post), dtype=bool), np.zeros(len(post), dtype=bool)
        pitched = on.copy()
        pitched[100:160] = False
        words = [self.word("S OW", 0.0, 0.6), self.word("M IY", 0.6, 1.0), self.word("T IY", 1.0, 2.0)]
        spans = [[(0.0, 0.1), (0.1, 1.3)], [(1.3, 1.5), (1.5, 1.6)], [(1.6, 1.7), (1.7, 2.2)]]
        confidence = [0.5, 0.245, 0.9]
        self.assertEqual(gen.put_back_pushed_words(words, spans, confidence, post, self.VOCAB, (on, pitched, off)), 1)
        self.assertAlmostEqual(spans[1][0][0], 0.6, delta=0.03)
        self.assertAlmostEqual(spans[1][-1][1], 1.1, delta=0.03)                    # its place ends where Whisper heard "tea" start
        self.assertEqual(spans[2], [(1.6, 1.7), (1.7, 2.2)])
        self.assertGreater(confidence[1], 0.245)


@unittest.skipUnless(HAVE, "needs librosa")
class UnheardWords(unittest.TestCase):
    """Words of a caption line that Whisper did not hear, and words the aligner found no place for."""
    VOCAB, heard, word = Alignment.VOCAB, Alignment.heard, staticmethod(Alignment.word)

    def test_word_is_found_anywhere_in_its_line(self):
        # Sung at 0.5 s, faintly; the heard words around it put its window at 2 - 3 s.
        post = self.heard(("[SIL]", 0.5, 0.9), ("M", 0.1, 0.3), ("AA", 0.4, 0.3), ("[SIL]", 3.0, 0.9))
        word = self.word("M AA", 2.0, 3.0, matched=False, window=(2.0, 3.0), limits=(0.0, 4.0))
        spans, _ = gen.forced_align(post, self.VOCAB, [word])
        self.assertAlmostEqual(spans[0][0][0], 0.5, delta=0.03)
        word["limits"] = (1.5, 4.0)                                                 # but never outside its line
        spans, _ = gen.forced_align(post, self.VOCAB, [word])
        self.assertGreaterEqual(spans[0][0][0], 1.5)

    def test_words_heard_nowhere_leave_the_heard_word_its_time(self):
        # Three seconds of loud singing the model calls silence: nothing says where the words are.
        # Whisper heard "so" at the start; the two words after it are left the time from 0.5 s on.
        post = self.heard(("[SIL]", 3.0, 0.9))
        on, off = np.ones(len(post), dtype=bool), np.zeros(len(post), dtype=bool)
        words = [self.word("S OW", 0.0, 1.0, limits=(0.0, 4.0))]
        words += [self.word(phone, 0.5, 3.0, matched=False, window=(0.5, 3.0), limits=(0.0, 4.0)) for phone in ("AA", "IY")]
        spans, _ = gen.forced_align(post, self.VOCAB, words, activity=(on, on, off))
        self.assertEqual([round(s[0][0], 2) for s in spans], [0.0, 0.5, 0.56])
        with mock.patch.object(gen, "UNHEARD_PULL", 0.0):                           # what the aligner does by itself
            crammed, _ = gen.forced_align(post, self.VOCAB, words, activity=(on, on, off))
        self.assertEqual([round(s[0][0], 2) for s in crammed], [0.0, 0.08, 0.14])
        # One of them heard after all, before that: there it is.
        heard = self.heard(("[SIL]", 0.2, 0.9), ("AA", 0.2, 0.9), ("[SIL]", 2.6, 0.9))
        spans, _ = gen.forced_align(heard, self.VOCAB, words, activity=(on, on, off))
        self.assertEqual([round(s[0][0], 2) for s in spans][:2], [0.0, 0.2])

    def test_squeezed_is_as_short_as_can_be_and_unlike_the_audio(self):
        words = [self.word("M IY", 0.0, 1.0)] * 3
        spans = [[(1.0, 1.02), (1.02, 1.08)], [(1.0, 1.02), (1.02, 1.08)], [(1.0, 1.02), (1.02, 1.3)]]
        self.assertEqual(gen.squeezed_words(words, spans, [0.1, 0.5, 0.1]), [True, False, False])

    def squeezed(self, post, words, spans, confidence, activity=None):
        was = [list(s) for s in spans]
        given = gen.give_squeezed_words_room(words, spans, confidence, post, self.VOCAB, activity)
        return given, spans, was

    def test_squeezed_word_gets_the_time_it_is_heard_in(self):
        # "so me tea": "so" ran on over "me", which got 0.08 s in front of "tea".
        post = self.heard(("S", 0.1, 0.9), ("OW", 0.5, 0.9), ("M", 0.1, 0.7), ("IY", 0.3, 0.7), ("T", 0.1, 0.9), ("IY", 0.5, 0.9))
        words = [self.word("S OW", 0.0, 0.6), self.word("M IY", 0.6, 1.0), self.word("T IY", 1.0, 1.6)]
        spans = [[(0.0, 0.1), (0.1, 0.92)], [(0.92, 0.94), (0.94, 1.0)], [(1.0, 1.1), (1.1, 1.6)]]
        confidence = [0.5, 0.05, 0.9]
        given, spans, was = self.squeezed(post, words, spans, confidence)
        self.assertEqual(given, 1)
        self.assertEqual(spans[0][0], was[0][0])
        self.assertAlmostEqual(spans[1][0][0], 0.6, delta=0.03)
        self.assertAlmostEqual(spans[1][-1][1], 1.0, delta=0.03)
        self.assertAlmostEqual(spans[2][0][0], 1.0, delta=0.03)
        self.assertGreater(confidence[1], 0.5)

    def test_squeezed_words_heard_nowhere_stay(self):
        # "so me me tea" where only "so tea" is sung: the two "me" are under the long "so" somewhere.
        post = self.heard(("S", 0.1, 0.9), ("OW", 1.2, 0.9), ("T", 0.1, 0.9), ("IY", 0.5, 0.9))
        words = [self.word(p, 0.0, 1.9, matched=False) for p in ("S OW", "M IY", "M IY", "T IY")]
        spans = [[(0.0, 0.1), (0.1, 1.14)], [(1.14, 1.16), (1.16, 1.22)], [(1.22, 1.24), (1.24, 1.3)], [(1.3, 1.4), (1.4, 1.9)]]
        given, spans, was = self.squeezed(post, words, spans, [0.5, 0.02, 0.02, 0.9])
        self.assertEqual((given, spans), (0, was))

    def test_heard_word_is_not_made_too_short_to_sing_for_it(self):
        # "ah me tea so": a quick "ah" that is heard for 0.13 s, then "me", heard nowhere, with 0.08 s.
        # With 0.13 s for "me", "ah" would be left 0.08 s: one stutter for another.
        def case(ah):
            post = self.heard(("AA", ah + 0.08, 0.9), ("T", 0.02, 0.9), ("IY", 0.1, 0.9), ("S", 0.1, 0.9), ("OW", 0.5, 0.9))
            words = [self.word("AA", 0.0, ah), self.word("M IY", ah, ah + 0.08, matched=False),
                     self.word("T IY", ah + 0.08, ah + 0.2), self.word("S OW", ah + 0.2, ah + 0.8)]
            spans = [[(0.0, ah)], [(ah, ah + 0.02), (ah + 0.02, ah + 0.08)], [(ah + 0.08, ah + 0.1), (ah + 0.1, ah + 0.2)],
                     [(ah + 0.2, ah + 0.3), (ah + 0.3, ah + 0.8)]]
            return self.squeezed(post, words, spans, [0.9, 0.02, 0.9, 0.9])
        given, spans, was = case(0.13)
        self.assertEqual((given, spans), (0, was))
        given, spans, was = case(0.32)                                              # a longer "ah" can spare it
        self.assertEqual(given, 1)
        self.assertGreaterEqual(spans[0][-1][1] - spans[0][0][0], 0.11 - 1e-6)
        self.assertGreaterEqual(spans[1][-1][1] - spans[1][0][0], 0.13 - 1e-6)

    def test_one_word_heard_nowhere_does_not_move_its_neighbour_far(self):
        # "so me toe": after "so", a second of singing the model cannot name, then a clear "oh". The
        # aligner could give all of that second to "me" - which is heard nowhere - and start "toe" at the end.
        post = self.heard(("S", 0.1, 0.9), ("OW", 0.3, 0.9), ("[SIL]", 1.0, 0.9), ("OW", 0.3, 0.9), ("[SIL]", 0.5, 0.9))
        loud = np.arange(len(post)) < 170
        activity = (loud, loud, np.zeros(len(post), dtype=bool))
        words = [self.word(p, 0.0, 2.2, matched=False) for p in ("S OW", "M IY", "T OW")]
        spans = [[(0.0, 0.1), (0.1, 0.4)], [(0.4, 0.42), (0.42, 0.48)], [(0.48, 0.5), (0.5, 1.7)]]
        given, spans, was = self.squeezed(post, words, spans, [0.9, 0.02, 0.13], activity)
        self.assertEqual((given, spans), (0, was))

    def test_word_starts_where_it_is_heard_not_in_a_hum_before_it(self):
        # "tea" was given the hum before it as well: its text on the hum, its own sound 0.6 s late.
        post = self.heard(("[SIL]", 1.0, 0.9), ("M", 0.6, 0.9), ("IY", 0.9, 0.9))
        on, off = np.ones(len(post), dtype=bool), np.zeros(len(post), dtype=bool)
        words = [self.word("T IY", 1.0, 2.5)]
        spans, confidence = [[(1.0, 1.02), (1.02, 2.5)]], [0.3]
        self.assertEqual(gen.start_words_where_heard(words, spans, confidence, post, self.VOCAB, (on, on, off)), 1)
        (lead, vowel), (_, end) = spans[0]
        self.assertAlmostEqual(vowel, 1.6, delta=0.015)                             # the vowel, where it is heard ...
        self.assertAlmostEqual(vowel - lead, 0.02, places=6)                        # ... its consonant in front of it
        self.assertEqual(end, 2.5)
        self.assertGreater(confidence[0], 0.4)
        # A held note the model cannot name may be the word's own vowel: the word stays.
        post = self.heard(("[SIL]", 1.6, 0.9), ("IY", 0.9, 0.9))
        spans, confidence = [[(1.0, 1.02), (1.02, 2.5)]], [0.3]
        self.assertEqual(gen.start_words_where_heard(words, spans, confidence, post, self.VOCAB, (on, on, off)), 0)
        self.assertEqual(spans, [[(1.0, 1.02), (1.02, 2.5)]])
        level = np.full(len(post), -8.0)
        self.assertEqual(gen.start_words_where_heard(words, spans, confidence, post, self.VOCAB, (on, on, off), level), 0)
        # ... unless the voice sets in anew where the vowel becomes clear: the hum before the word ended there.
        level[150:160], level[160:] = -15.0, 0.0
        self.assertEqual(gen.start_words_where_heard(words, spans, confidence, post, self.VOCAB, (on, on, off), level), 1)
        self.assertAlmostEqual(spans[0][1][0], 1.6, delta=0.015)
        self.assertEqual(spans[0][1][1], 2.5)


@unittest.skipUnless(HAVE, "needs librosa")
class WordsBeginningWithH(unittest.TestCase):
    """A word that begins with an "h" nobody heard, sung straight on from a word that ends in a vowel."""
    VOCAB = {name: k for k, name in enumerate(["[SIL]", "[UNK]", "AA", "IY", "EH", "N", "Z", "HH"])}
    heard, word = Alignment.heard, staticmethod(Alignment.word)

    def started(self, tail=("EH", 0.2, 0.6), blip=("N", 0.04, 0.5), vowel=0.9, first="AA", ends=0.3, h=None, attack=False,
                notes=(64.0, 66.0), pitch=True):
        """How many words start_words_where_heard moves, and where "he's" then starts ("ah he's": "ah" until
        0.3 s, its tail, a blip, "ee" from 0.54 s, "z" from 0.64 s; aligned with "he's" from 0.3 s)."""
        post = self.heard(("AA", 0.3, 0.9), tail, blip, ("IY", 0.1, vowel), ("Z", 0.1, 0.9))
        if h:
            post[30:32] = self.heard(("HH", 0.02, h))
        on, off = np.ones(len(post), dtype=bool), np.zeros(len(post), dtype=bool)
        level = np.full(len(post), -5.0)
        if attack:
            level[:30] = -12.0
        tone = np.where(np.arange(len(post)) < 50, *notes)
        words = [self.word(first, 0.0, 0.3), self.word("HH IY Z", 0.3, 0.74)]
        spans, confidence = [[(0.0, ends)] * len(words[0]["phones"]), [(0.3, 0.32), (0.32, 0.64), (0.64, 0.74)]], [0.5, 0.3]
        moved = gen.start_words_where_heard(words, spans, confidence, post, self.VOCAB, (on, on, off), level, tone if pitch else None)
        self.assertEqual(spans[0][-1], (0.0, spans[1][0][0] if moved else ends))    # the tail is the word before
        return moved, spans[1]

    def test_word_starts_on_the_note_its_vowel_is_heard_on(self):
        # The aligner put the "h" where "ah" ends: "he's" on the tail of that note, its sound on the next one.
        moved, (h, vowel, z) = self.started()
        self.assertEqual(moved, 1)
        self.assertAlmostEqual(vowel[0], 0.54, places=6)
        self.assertAlmostEqual(h[0], 0.52, places=6)                                # the "h" in front of it
        self.assertEqual((vowel[1], z), (0.64, (0.64, 0.74)))

    def test_word_stays_where_it_was_put(self):
        was = [(0.3, 0.32), (0.32, 0.64), (0.64, 0.74)]
        for why, case in (("the same note: a word drawn out", dict(notes=(64.0, 64.0))),
                          ("no pitch to tell by", dict(pitch=False)),
                          ("the voice sets in where the word was put", dict(attack=True)),
                          ("the h is heard where it was put", dict(h=0.9)),
                          ("its vowel is heard before as well", dict(tail=("IY", 0.2, 0.39), vowel=0.7)),
                          ("nothing between the tail and the vowel", dict(blip=("EH", 0.04, 0.6))),
                          ("the word before ends in a consonant", dict(first="AA N")),
                          ("the word before ends earlier", dict(ends=0.2))):
            with self.subTest(why):
                self.assertEqual(self.started(**case), (0, was))


@unittest.skipUnless(HAVE, "needs librosa")
class SqueezedSyllables(unittest.TestCase):
    @staticmethod
    def words(squeezed, last_fit):
        """"oh that boy he's": a long "oh", then two words of 0.12 s each, then a quick "he's" and a rest."""
        def word(text, start, end, **more):
            return dict({"text": text, "syllables": [start], "first": start, "end": end, "confidence": 0.05}, **more)
        return [word("oh", 1.0, 2.0, confidence=0.5), word("that", 2.0, 2.12, squeezed=squeezed),
                word("boy", 2.12, 2.24, squeezed=squeezed), word("he's", 2.24, 2.4, confidence=last_fit),
                word("gone", 3.0, 3.5, confidence=0.5)]

    def spread(self, squeezed, last_fit=0.5):
        words = self.words(squeezed, last_fit)
        midi = np.full(int(4.0 / gen.FRAME_SEC), 60.0)
        given = gen.spread_squeezed_syllables(words, midi)
        return given, [round(w["syllables"][0], 2) for w in words]

    def test_words_the_aligner_found_no_place_for_share_the_long_note(self):
        # 0.12 s is longer than a squeezed syllable (0.1 s): by its length alone, nothing happens ...
        self.assertEqual(self.spread(False), (0, [1.0, 2.0, 2.12, 2.24, 3.0]))
        # ... but the aligner had given both words the least it can, where nothing sounds like them.
        self.assertEqual(self.spread(True), (2, [1.0, 1.41, 1.83, 2.24, 3.0]))

    def test_quick_word_next_to_them_stays_if_it_was_heard_there(self):
        self.assertEqual(self.spread(True, last_fit=0.5)[1][3], 2.24)
        self.assertNotEqual(self.spread(True, last_fit=0.05)[1][3], 2.24)          # not heard there: it shares too

    def test_quick_words_that_begin_on_a_new_note_stay(self):
        # The pitch steps up three semitones where "that" begins: that is where it is sung.
        words, midi = self.words(True, 0.5), np.full(int(4.0 / gen.FRAME_SEC), 60.0)
        midi[int(round(2.0 / gen.FRAME_SEC)):] = 63.0
        self.assertEqual(gen.spread_squeezed_syllables(words, midi), 0)
        self.assertEqual([round(w["syllables"][0], 2) for w in words], [1.0, 2.0, 2.12, 2.24, 3.0])
        # A step inside the long note is no reason to stay: that is a note for one of them.
        words, midi = self.words(True, 0.5), np.full(int(4.0 / gen.FRAME_SEC), 60.0)
        midi[int(round(1.5 / gen.FRAME_SEC)):] = 63.0
        self.assertEqual(gen.spread_squeezed_syllables(words, midi), 2)
        self.assertAlmostEqual(words[1]["syllables"][0], 1.5, delta=0.07)

    def test_words_the_aligner_did_find_stay(self):
        words = self.words(True, 0.5)
        words[1]["confidence"] = 0.2                                               # "that" sounds like the audio there
        self.assertEqual(gen.spread_squeezed_syllables(words, np.full(int(4.0 / gen.FRAME_SEC), 60.0)), 0)
        self.assertEqual([round(w["syllables"][0], 2) for w in words], [1.0, 2.0, 2.12, 2.24, 3.0])

    def test_long_word_after_them_keeps_its_start_if_it_is_sung_there(self):
        def line(fit):                # "to that boy it": two squeezed words in front of a long "it"
            def word(text, start, end, **more):
                return dict({"text": text, "syllables": [start], "first": start, "end": end, "confidence": 0.05}, **more)
            return [word("to", 1.0, 1.15, confidence=0.5), word("that", 1.15, 1.27, squeezed=True),
                    word("boy", 1.27, 1.39, squeezed=True), word("it", 1.39, 2.24, confidence=fit),
                    word("gone", 3.0, 3.5, confidence=0.5)]
        flat = np.full(int(4.0 / gen.FRAME_SEC), 60.0)
        self.assertEqual(gen.spread_squeezed_syllables(line(0.05), flat), 2)       # "it" was heard nowhere either
        words = line(0.5)                                                           # the aligner found it there
        self.assertEqual(gen.spread_squeezed_syllables(words, flat), 0)
        self.assertEqual(words[3]["syllables"][0], 1.39)
        words, stepped = line(0.05), flat.copy()                                    # it begins on a new note
        stepped[int(round(1.39 / gen.FRAME_SEC)):] = 57.0
        self.assertEqual(gen.spread_squeezed_syllables(words, stepped), 0)
        self.assertEqual(words[3]["syllables"][0], 1.39)

    def test_stutter_is_shared_out_whatever_the_pitch_does(self):
        # Two syllables of 0.06 s each: nobody sings that, wherever the notes change and whatever was found.
        def word(text, start, end, fit=0.5):
            return {"text": text, "syllables": [start], "first": start, "end": end, "confidence": fit}
        words = [word("oh", 1.0, 2.0), word("that", 2.0, 2.06, 0.2), word("boy", 2.06, 2.12, 0.05),
                 word("he's", 2.12, 2.4), word("gone", 3.0, 3.5)]
        midi = np.full(int(4.0 / gen.FRAME_SEC), 60.0)
        midi[int(round(2.0 / gen.FRAME_SEC)):] = 63.0
        self.assertEqual(gen.spread_squeezed_syllables(words, midi), 2)
        self.assertLess(words[1]["syllables"][0], 1.6)

    def test_long_note_is_reached_past_a_word_heard_nowhere(self):
        # "to that boy like it": a quick "to" that was heard, two squeezed words, a "like" of 0.25 s that
        # was heard nowhere - neither squeezed nor long - and a long "it".
        def word(text, start, end, **more):
            return dict({"text": text, "syllables": [start], "first": start, "end": end, "confidence": 0.05}, **more)
        words = [word("to", 1.0, 1.15, confidence=0.5), word("that", 1.15, 1.27, squeezed=True),
                 word("boy", 1.27, 1.39, squeezed=True), word("like", 1.39, 1.64), word("it", 1.64, 2.24),
                 word("gone", 3.0, 3.5, confidence=0.5)]
        self.assertEqual(gen.spread_squeezed_syllables(words, np.full(int(4.0 / gen.FRAME_SEC), 60.0)), 2)
        for word, start in zip(words, (1.0, 1.15, 1.4225, 1.695, 1.9675, 3.0)):     # the four share 1.09 s
            self.assertAlmostEqual(word["syllables"][0], start, places=6)


@unittest.skipUnless(HAVE, "needs librosa")
class WordlessSinging(unittest.TestCase):
    """Singing without words gets a note per vowel it is sung on (vowel_segments)."""

    VOCAB = {"AA": 0, "UW": 1, "M": 2}

    def heard(self, *spans):
        """The aligner's phoneme probabilities for (seconds, phoneme), (seconds, phoneme) ... sung in a row."""
        rows = []
        for seconds, phone in spans:
            row = np.full(len(self.VOCAB), 0.05)
            row[self.VOCAB[phone]] = 0.9
            rows += [row] * int(round(seconds / gen.ALIGN_FRAME))
        return np.array(rows)

    def test_vowel_that_changes_starts_a_new_note(self):
        segments = gen.vowel_segments(self.heard((0.6, "UW"), (0.8, "AA")), self.VOCAB, 0.0, 1.4)
        self.assertEqual([word for _, _, word in segments], ["ooh", "ah"])
        self.assertEqual((segments[0][0], segments[-1][1]), (0.0, 1.4))
        self.assertAlmostEqual(segments[0][1], 0.6, delta=0.08)             # (the smoothing blurs the change)
        self.assertEqual(segments[0][1], segments[1][0])

    def test_first_moment_of_another_vowel_is_no_note_of_its_own(self):
        # A few hundredths of a second of "ooh" before a long "ah": it was a note too short to sing.
        for opening in (0.01, 0.04, 0.08):
            post = self.heard((opening, "UW"), (1.0, "AA"))
            self.assertEqual(gen.vowel_segments(post, self.VOCAB, 0.0, 1.0 + opening), [(0.0, 1.0 + opening, "ah")])
        # ... but an "ooh" held for a moment before the "ah" is sung as one.
        segments = gen.vowel_segments(self.heard((0.15, "UW"), (1.0, "AA")), self.VOCAB, 0.0, 1.15)
        self.assertEqual([word for _, _, word in segments], ["ooh", "ah"])
        self.assertGreaterEqual(segments[0][1] - segments[0][0], gen.VOWEL_OPENING)

    def test_wordless_notes_are_long_enough_to_sing(self):
        frames = int(round(3.0 / gen.FRAME_SEC))
        sung = np.zeros(frames, dtype=bool)
        sung[int(1.0 / gen.FRAME_SEC):int(2.5 / gen.FRAME_SEC)] = True
        midi = np.where(sung, 64.0, np.nan)
        post = np.concatenate([self.heard((1.0, "M")), self.heard((0.03, "UW"), (1.47, "AA")), self.heard((0.5, "M"))])
        notes, added = gen.hum_notes([], sung, midi, None, post=post, vocab=self.VOCAB)
        self.assertEqual(added, len(notes))
        self.assertEqual([note["lyric"] for note in notes], ["ah"])
        self.assertTrue(all(note["end"] - note["start"] >= gen.MIN_NOTE for note in notes))


@unittest.skipUnless(HAVE, "needs librosa")
class Sync(unittest.TestCase):
    WARNING = "weak match between the backing track"

    def said(self, backing_seconds, offset, match):
        song = np.zeros(gen.SYNC_SR * 10, dtype=np.float32)
        audio = {"song.wav": song, "vocals.wav": song,
                 "backing.wav": np.zeros(int(gen.SYNC_SR * backing_seconds), dtype=np.float32)}
        maps = iter([[(0.0, 10.0, 0.0, 36.0)], [(0.0, backing_seconds, offset, match)]])
        with mock.patch.object(gen, "load_audio", lambda path, sr=None: (audio[Path(path).name], sr, None)), \
                mock.patch.object(gen, "offset_map", lambda reference, other: next(maps)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            gen.plan_sync("vocals.wav", "backing.wav", "song.wav")
        return out.getvalue()

    @staticmethod
    def music(seconds, seed=1):
        """Short notes at random moments and pitches: something with a rhythm to line up by."""
        rng = np.random.default_rng(seed)
        y = np.zeros(int(gen.SYNC_SR * seconds), dtype=np.float32)
        ring = np.arange(int(0.12 * gen.SYNC_SR)) / gen.SYNC_SR
        at = 0.0
        while at < seconds - 0.15:
            a = int(at * gen.SYNC_SR)
            note = np.sin(2 * np.pi * rng.uniform(200, 4000) * ring) * np.exp(-ring * 30) * rng.uniform(0.3, 1.0)
            y[a:a + len(note)] += note[:len(y) - a].astype(np.float32)
            at += rng.uniform(0.08, 0.3)
        return y

    def test_vocals_that_run_on_after_the_song_are_one_piece(self):
        # The song ends on a phrase it has had before; the vocal file starts 6 s in and fades out
        # 3 s after the song has ended. That tail was "found" at the earlier phrase and pasted there.
        sr, phrase = gen.SYNC_SR, 5 * gen.SYNC_SR // 2
        song = self.music(40.0)
        song[-phrase:] = song[10 * sr:10 * sr + phrase]
        vocals = np.concatenate([song[6 * sr:], np.zeros(3 * sr, dtype=np.float32)])
        pieces = gen.offset_map(song, vocals)
        self.assertEqual(len(pieces), 1)
        self.assertAlmostEqual(pieces[0][2], 6.0, delta=0.02)

    def test_vocals_that_start_before_the_song_are_one_piece(self):
        sr, phrase = gen.SYNC_SR, 5 * gen.SYNC_SR // 2
        song = self.music(40.0, seed=2)
        song[:phrase] = song[30 * sr:30 * sr + phrase]
        vocals = np.concatenate([np.zeros(3 * sr, dtype=np.float32), song[:34 * sr]])
        pieces = gen.offset_map(song, vocals)
        self.assertEqual(len(pieces), 1)
        self.assertAlmostEqual(pieces[0][2], -3.0, delta=0.02)

    def test_a_real_cut_is_still_found(self):
        sr = gen.SYNC_SR
        song = self.music(40.0, seed=3)
        vocals = np.concatenate([song[:15 * sr], song[20 * sr:]])           # the vocal file lacks five seconds
        pieces = gen.offset_map(song, vocals)
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(pieces[0][2], 0.0, delta=0.02)
        self.assertAlmostEqual(pieces[1][2], 5.0, delta=0.02)
        self.assertAlmostEqual(pieces[0][1], 15.0, delta=0.3)
        self.assertEqual(gen.doubled_pieces(pieces), [])

    def test_piece_on_top_of_a_longer_one_is_a_look_alike(self):
        whole, tail = (0.0, 207.5, 11.5, 30.0), (207.5, 210.5, -116.5, 21.0)
        self.assertEqual(gen.doubled_pieces([whole, tail]), [1])
        self.assertEqual(gen.doubled_pieces([tail, whole]), [0])
        self.assertEqual(gen.doubled_pieces([whole]), [])
        self.assertEqual(gen.doubled_pieces([(0.0, 100.0, 10.0, 30.0), (100.0, 200.0, 5.0, 30.0)]), [])   # 5 s shared of 100
        self.assertEqual(gen.doubled_pieces([(0.0, 60.0, 0.0, 30.0), (60.0, 80.0, -40.0, 30.0),            # a chorus again,
                                             (80.0, 120.0, -20.0, 30.0)]), [1])                             # then the song goes on

    def test_look_alike_is_not_written_over_the_song(self):
        song = np.zeros(gen.SYNC_SR * 10, dtype=np.float32)
        audio = {"song.wav": song, "vocals.wav": song}
        found = [(0.0, 8.0, 1.0, 30.0), (8.0, 9.0, -5.0, 21.0)]
        with mock.patch.object(gen, "load_audio", lambda path, sr=None: (audio[Path(path).name], sr, None)), \
                mock.patch.object(gen, "offset_map", lambda reference, other: found), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            plan = gen.plan_sync("vocals.wav", None, "song.wav")
        self.assertEqual(plan, [(0.0, 8.0, 1.0)])
        self.assertIn("they stay where they are", out.getvalue())

    def test_stem_of_the_song_itself_needs_no_warning(self):
        self.assertNotIn(self.WARNING, self.said(10.0, 0.0, 17.0))

    def test_another_file_matching_weakly_gets_one(self):
        self.assertIn(self.WARNING, self.said(9.0, 0.0, 17.0))              # not as long as the song
        self.assertIn(self.WARNING, self.said(10.0, 0.5, 17.0))             # does not start with it
        self.assertNotIn(self.WARNING, self.said(9.0, 0.5, 30.0))           # a clear match


@unittest.skipUnless(HAVE, "needs librosa")
class LyricsPastTheRecording(unittest.TestCase):
    """Lyrics that go on where the recording does not are left out, not squeezed in."""

    @staticmethod
    def heard(*words):
        return [{"start": float(s), "end": float(e), "text": t} for s, e, t in words]

    def align(self, words, lyrics):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            out = gen.align_lyrics(words, lyrics.split())
        return out, said.getvalue()

    def test_lines_after_the_end_of_the_recording_are_left_out(self):
        # The recording ends on "ribbon"; what Whisper wrote after it has no length.
        words = self.heard((10.0, 10.4, "tied"), (10.4, 10.8, "with"), (10.8, 11.2, "blue"), (11.2, 11.9, "ribbon"),
                           (11.9, 11.9, "Fine"), (11.9, 11.9, "you"))
        out, said = self.align(words, "tied with blue ribbon the submarine sank slowly into the dark water below")
        self.assertEqual([w["text"] for w in out], ["tied", "with", "blue", "ribbon"])
        self.assertEqual([(w["start"], w["end"]) for w in out], [(w["start"], w["end"]) for w in words[:4]])
        self.assertIn("9 lyric words", said)
        self.assertIn("left out", said)

    def test_a_verse_the_recording_leaves_out_is_left_out(self):
        words = self.heard((1.0, 1.5, "one"), (1.5, 2.0, "two"), (2.0, 2.02, "uh"), (2.05, 2.5, "three"), (2.5, 3.0, "four"))
        out, said = self.align(words, "one two this whole line is not sung here three four")
        self.assertEqual([w["text"] for w in out], ["one", "two", "three", "four"])
        self.assertIn("left out", said)

    def test_a_word_whisper_gave_no_length_is_kept(self):
        # Whisper does that to words it heard: one or two of them the aligner finds room for.
        words = self.heard((1.0, 1.5, "wait"), (1.5, 1.5, "till"), (1.5, 2.0, "you"), (2.0, 2.5, "see"))
        out, said = self.align(words, "wait til you see")
        self.assertEqual([w["text"] for w in out], ["wait", "til", "you", "see"])
        self.assertNotIn("left out", said)

    def test_words_whisper_drew_a_word_out_over_are_kept(self):
        # "two" was written down seven seconds long: the line it missed is in there.
        words = self.heard((1.0, 1.5, "one"), (1.5, 9.0, "two"), (9.0, 9.02, "uh"), (9.05, 9.5, "three"))
        out, said = self.align(words, "one two this whole line is sung here three")
        self.assertEqual(len(out), 9)
        self.assertNotIn("left out", said)

    def test_what_whisper_writes_after_the_end_is_not_matched_to_the_lines_that_are_not_sung(self):
        # Out of sound it repeats words of its prompt - the lyrics - with no length.
        pile = [(11.9, 11.9, w) for w in "the bell above the door and like".split()]
        words = self.heard((10.0, 10.4, "tied"), (10.4, 10.8, "with"), (10.8, 11.2, "blue"), (11.2, 11.9, "ribbon"), *pile)
        out, said = self.align(words, "tied with blue ribbon the submarine sank slowly into the dark its lights growing "
                                      "smaller and smaller like a coin dropped down a well")
        self.assertEqual([w["text"] for w in out], ["tied", "with", "blue", "ribbon"])
        self.assertIn("left out", said)

    def test_the_last_words_of_a_song_written_down_without_a_length_are_kept(self):
        # Whisper drew "in" out over the ending and piled the rest up behind it; one repeat it missed.
        pile = [(20.0, 20.0, w) for w in "my bones I'm waking up I'm waking up".split()]
        words = self.heard((3.0, 3.4, "I"), (3.4, 3.8, "feel"), (3.8, 4.2, "it"), (4.2, 20.0, "in"), *pile)
        out, said = self.align(words, "I feel it in my bones I'm waking up I'm waking up I'm waking up")
        self.assertEqual([w["text"] for w in out][:12], "I feel it in my bones I'm waking up I'm waking up".split())
        self.assertNotIn("left out", said)

    def test_words_that_have_room_are_kept(self):
        words = self.heard((1.0, 1.5, "one"), (1.5, 2.0, "two"), (2.0, 4.0, "mumble"), (4.0, 4.5, "three"))
        out, said = self.align(words, "one two here are five words sung three")
        self.assertEqual(len(out), 8)
        self.assertNotIn("left out", said)


if __name__ == "__main__":
    unittest.main()
