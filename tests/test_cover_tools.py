"""Tests for the cover tools' file handling: make_cover.py, make_covers.py, render_covers.py, cover_steps.py,
and for the files mix_cover.py writes (standard library and numpy only, but for the tests that work on
sound, which are skipped where librosa is not installed).

    python -m unittest discover -s tests
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cover_steps             # noqa: E402
import make_cover as mc        # noqa: E402
import make_covers             # noqa: E402
import render_covers           # noqa: E402

BIG = b"\0" * 120_000          # an export is at least 100 000 bytes


class TextFiles(unittest.TestCase):
    """Lyrics and song lists are typed in Notepad, which saves in more than one encoding."""

    TEXT = "Café – it’s déjà vu\nsecond line"

    def read(self, raw):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lyrics.txt"
            path.write_bytes(raw)
            return mc.read_text(path)

    def test_utf8_with_and_without_mark(self):
        self.assertEqual(self.read(self.TEXT.encode("utf-8")), self.TEXT)
        self.assertEqual(self.read(self.TEXT.encode("utf-8-sig")), self.TEXT)

    def test_utf16(self):
        self.assertEqual(self.read(self.TEXT.encode("utf-16")), self.TEXT)
        self.assertEqual(self.read(b"\xfe\xff" + self.TEXT.encode("utf-16-be")), self.TEXT)

    def test_ansi(self):
        self.assertEqual(self.read(self.TEXT.encode("cp1252")), self.TEXT)

    def test_own_lyrics_in_ansi_are_found(self):
        with tempfile.TemporaryDirectory() as folder:
            words = "né " * 12
            (Path(folder) / "lyrics.txt").write_bytes(words.encode("cp1252"))
            self.assertEqual(mc.own_lyrics(Path(folder)), Path(folder) / "lyrics.txt")

    def test_song_list_in_ansi(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "songs.txt"
            path.write_bytes("# my songs\nhttps://example.com/a | Déjà Vu | Beyoncé\n\nhttps://example.com/b\n".encode("cp1252"))
            self.assertEqual(make_covers.read_songs([str(path)]),
                             [("https://example.com/a", "Déjà Vu", "Beyoncé"), ("https://example.com/b", "", "")])


class MovedCover(unittest.TestCase):
    """cover.json names its files with full paths; the cover folder may have been moved since."""

    def make(self, root):
        old, new = Path(root).resolve() / "old place" / "A - B", Path(root).resolve() / "new place" / "A - B"
        (new / "separated" / "htdemucs").mkdir(parents=True)
        for name in ("A - B.tlpx", "song.wav", "separated/htdemucs/vocals.wav", "separated/htdemucs/no_vocals.wav"):
            (new / name).write_bytes(b"x")
        given = Path(root).resolve() / "my own instrumental.wav"
        given.write_bytes(b"x")
        state = {"name": "A - B", "folder": str(old), "app": "tunelab", "project": str(old / "A - B.tlpx"),
                 "analysed_vocal": str(old / "separated" / "htdemucs" / "vocals.wav"), "instrumental": str(given),
                 "song": str(old / "song.wav"), "offset": 0.0, "reference_offset": 0.0, "opened_at": 5.0}
        (new / "cover.json").write_text(json.dumps(state), encoding="utf-8")
        return old, new, given, state

    def test_paths_follow_the_folder(self):
        with tempfile.TemporaryDirectory() as root:
            old, new, given, _ = self.make(root)
            state = mc.read_state(new)
            self.assertEqual(state["folder"], str(new))
            self.assertEqual(state["project"], str(new / "A - B.tlpx"))
            self.assertEqual(state["analysed_vocal"], str(new / "separated" / "htdemucs" / "vocals.wav"))
            self.assertEqual(state["song"], str(new / "song.wav"))
            self.assertEqual(state["instrumental"], str(given))             # kept elsewhere: stays where it is
            self.assertEqual(state["opened_at"], 5.0)

    def test_cover_that_was_not_moved_is_left_alone(self):
        with tempfile.TemporaryDirectory() as root:
            old, new, given, state = self.make(root)
            state["folder"] = str(new)
            (new / "cover.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(mc.read_state(new), state)

    def test_no_state(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(mc.read_state(root), {})
            (Path(root) / "cover.json").write_text("{ cut off", encoding="utf-8")
            self.assertEqual(mc.read_state(root), {})
            (Path(root) / "cover.json").write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(mc.read_state(root), {})

    def test_moved_cover_is_not_called_broken(self):
        with tempfile.TemporaryDirectory() as root:
            old, new, given, _ = self.make(root)
            self.assertEqual(render_covers.cover_status(new)[1], "to do")


class MadeAgain(unittest.TestCase):
    """--redo starts from the vocals that were given, not from the copy re-assembled for the analysis."""

    def cover(self, root, analysed="vocals_synced.wav", files=("vocals.wav", "vocals_synced.wav", "song.wav")):
        folder = Path(root).resolve() / "A - B"
        folder.mkdir()
        for name in files:
            (folder / name).write_bytes(b"x")
        state = {"name": "A - B", "folder": str(folder), "app": "tunelab", "analysed_vocal": str(folder / analysed),
                 "song": str(folder / "song.wav"), "vocals_given": True, "title": "B", "artist": "A"}
        (folder / "cover.json").write_text(json.dumps(state), encoding="utf-8")
        args = mc.parse_args(["--redo", str(folder)])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(mc.redo_from(args))
        return folder, args

    def test_vocals_are_lined_up_again_from_the_file_that_was_given(self):
        with tempfile.TemporaryDirectory() as root:
            folder, args = self.cover(root)
            self.assertEqual(args.vocals, str(folder / "vocals.wav"))
            self.assertEqual(args.song, str(folder / "song.wav"))

    def test_given_file_of_another_type(self):
        with tempfile.TemporaryDirectory() as root:
            folder, args = self.cover(root, files=("vocals.mp3", "vocals.en.vtt", "vocals_synced.wav", "song.wav"))
            self.assertEqual(args.vocals, str(folder / "vocals.mp3"))

    def test_copy_is_used_when_the_given_file_is_gone(self):
        with tempfile.TemporaryDirectory() as root:
            folder, args = self.cover(root, files=("vocals_synced.wav", "song.wav"))
            self.assertEqual(args.vocals, str(folder / "vocals_synced.wav"))

    def test_vocals_that_needed_no_copy(self):
        with tempfile.TemporaryDirectory() as root:
            folder, args = self.cover(root, analysed="vocals.wav", files=("vocals.wav", "song.wav"))
            self.assertEqual(args.vocals, str(folder / "vocals.wav"))


class VideoNames(unittest.TestCase):
    """The song and its artist are read from the video's name - and a lyric video says so in it."""

    def names(self, title, uploader="Some Channel"):
        return mc.title_and_artist({"title": title, "uploader": uploader})

    def test_lyric_video(self):
        for title in ("Nova - Lanterns - Lyrics", "Nova - Lanterns (Lyrics)", "Nova - Lanterns Lyrics",
                      "Nova – Lanterns | Official Lyric Video", "Nova - Lanterns with lyrics HD",
                      "Nova - Lanterns [Official Video]", "Nova - Lanterns - Official Music Video - HD"):
            self.assertEqual(self.names(title), ("Lanterns", "Nova"), title)

    def test_no_artist_in_the_name(self):
        self.assertEqual(self.names("Lanterns Lyrics", "Nova"), ("Lanterns", "Nova"))
        self.assertEqual(self.names("Lanterns - Lyrics", "NovaVEVO"), ("Lanterns", "Nova"))

    def test_song_named_like_a_video_keeps_its_name(self):
        self.assertEqual(self.names("LSD - Audio", "LSD"), ("Audio", "LSD"))
        self.assertEqual(self.names("Lyrics", "Someone"), ("Lyrics", "Someone"))
        self.assertEqual(self.names("Nova - Lyrics", "Nova"), ("Lyrics", "Nova"))
        self.assertEqual(self.names("Kill The Video", "Band"), ("Kill The Video", "Band"))

    def test_song_before_the_artist_on_the_artists_own_channel(self):
        self.assertEqual(self.names("Lanterns - Nova", "Nova"), ("Lanterns", "Nova"))
        self.assertEqual(self.names("Nova - Lanterns", "Nova"), ("Lanterns", "Nova"))

    def test_music_tags_come_first(self):
        info = {"track": "Lanterns", "artist": "NOVA, Someone Else", "title": "something - else"}
        self.assertEqual(mc.title_and_artist(info), ("Lanterns", "NOVA"))


class Edits(unittest.TestCase):
    def test_gap_too_short_to_be_a_rest_is_no_difference_between_the_files(self):
        ust = [{"start": 1.0, "end": 1.5, "tone": 60, "lyric": "one"},
               {"start": 1.509, "end": 2.0, "tone": 62, "lyric": "two"}]
        tlpx = [dict(ust[0], end=1.509), dict(ust[1])]                    # the .tlpx has it closed
        self.assertEqual(cover_steps.keys(ust, 120.0, True), cover_steps.keys(tlpx, 120.0, True))
        self.assertEqual(cover_steps.merge(ust, tlpx, 120.0, True, "ust")[1], {"changed": 0, "added": 0, "removed": 0})
        moved = [dict(ust[0], end=1.6), dict(ust[1], start=1.6)]          # a real edit still is one
        self.assertEqual(cover_steps.merge(ust, moved, 120.0, True, "ust")[1], {"changed": 2, "added": 0, "removed": 0})


class Exports(unittest.TestCase):
    def test_newest_export_with_the_main_vocal_first(self):
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "Export"
            export.mkdir()
            state = {"project": str(Path(folder) / "A - B.tlpx"), "layers": ["Backing vocal"]}
            self.assertEqual(mc.latest_export(folder, state), [])
            for name, age in (("A - B_vocal.wav", 0), ("Backing vocal.wav", 5), ("A - B_vocal (1).wav", 8),
                              ("earlier take.wav", 4000)):
                (export / name).write_bytes(BIG)
                os.utime(export / name, (1_700_000_000 - age, 1_700_000_000 - age))
            (export / "scrap.wav").write_bytes(b"too small to be an export")
            self.assertEqual([p.name for p in mc.latest_export(folder, state)], ["A - B_vocal.wav", "Backing vocal.wav"])
            self.assertEqual([p.name for p in mc.latest_export(folder, dict(state, layers=[]))], ["A - B_vocal.wav"])
            self.assertEqual(sorted(p.name for p in mc._exports(export, since=1_700_000_000 - 6)),
                             ["A - B_vocal.wav", "Backing vocal.wav"])

    def test_main_vocal_next_to_a_copy_of_its_track(self):
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "Export"
            export.mkdir()
            state = {"project": str(Path(folder) / "A - B.tlpx"), "layers": ["Backing vocal"]}
            for track in ("Backing vocal", "Cover vocal copy", "Cover vocal"):
                (export / f"A - B_vocal_{track}.wav").write_bytes(BIG)
                os.utime(export / f"A - B_vocal_{track}.wav", (1_700_000_000, 1_700_000_000))
            self.assertEqual([p.name for p in mc.latest_export(folder, state)],
                             ["A - B_vocal_Cover vocal.wav", "A - B_vocal_Backing vocal.wav",
                              "A - B_vocal_Cover vocal copy.wav"])

    def test_file_that_is_gone_is_not_settled(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(mc._settled(Path(folder) / "being replaced.wav", pause=0.0))
            path = Path(folder) / "done.wav"
            path.write_bytes(BIG)
            self.assertEqual(mc._settled(path, pause=0.0), (path.stat().st_mtime, len(BIG)))


class Status(unittest.TestCase):
    def cover(self, folder):
        folder = Path(folder).resolve()
        project = folder / "A - B.tlpx"
        project.write_bytes(b"x")
        os.utime(project, (1_700_000_000, 1_700_000_000))
        (folder / "cover.json").write_text(json.dumps({"name": "A - B", "folder": str(folder), "app": "tunelab",
                                                         "project": str(project)}), encoding="utf-8")
        return folder, project

    def test_mixed_with_an_mp3_or_only_a_wav(self):
        for ending in (".mp3", ".wav"):
            with tempfile.TemporaryDirectory() as root:
                folder, project = self.cover(root)
                self.assertEqual(render_covers.cover_status(folder)[1], "to do")
                mix = folder / f"A - B (cover){ending}"
                mix.write_bytes(b"x")
                os.utime(mix, (1_700_000_100, 1_700_000_100))
                self.assertEqual(render_covers.cover_status(folder)[1], "mixed", ending)
                os.utime(project, (1_700_000_200, 1_700_000_200))          # the project was changed after the mix
                self.assertEqual(render_covers.cover_status(folder)[1], "to do", ending)

    def test_broken(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(render_covers.cover_status(root)[1], "broken")           # no cover.json
            folder, project = self.cover(root)
            project.unlink()
            self.assertEqual(render_covers.cover_status(folder)[1], "broken")         # no project
            (folder / "cover.json").write_text(json.dumps({"name": "A - B"}), encoding="utf-8")
            self.assertEqual(render_covers.cover_status(folder)[1], "broken")         # none named


@unittest.skipUnless(importlib.util.find_spec("librosa") is not None, "needs librosa")
class CopiedEdits(unittest.TestCase):
    """Step 3 on a cover whose .ustx and .tlpx hold pitch that differs - as the generator's two files do in places."""
    NOTES = [{"start": 1.0, "end": 1.5, "tone": 60, "lyric": "one"}, {"start": 1.5, "end": 2.2, "tone": 62, "lyric": "two"},
             {"start": 3.0, "end": 3.6, "tone": 60, "lyric": "three"}]

    def sung(self, sharp=0.0):
        import diffsingerGenbasedoffvocals as gen
        midi = np.full(int(4.0 / gen.FRAME_SEC), np.nan)
        for note in self.NOTES:
            midi[int(round(note["start"] / gen.FRAME_SEC)):int(round(note["end"] / gen.FRAME_SEC))] = note["tone"]
        midi += 0.15 * np.sin(np.arange(len(midi)) * gen.FRAME_SEC * 2 * np.pi * 5.5)     # a voice is never ruler-straight
        midi[int(round(3.1 / gen.FRAME_SEC)):int(round(3.5 / gen.FRAME_SEC))] += sharp
        return midi

    def write_ustx(self, folder, sharp):
        import diffsingerGenbasedoffvocals as gen
        gen.write_ustx(self.NOTES, folder / "Song.ustx", folder / "vocals.wav", 120.0,
                       gen.pitch_deviation_curve(self.NOTES, self.sung(sharp), 960.0), None,
                       "OpenUtau.Core.DefaultPhonemizer", reference_track=False)

    def cover(self, root, marks):
        import diffsingerGenbasedoffvocals as gen
        import tunelab_project as tlq
        folder = Path(root).resolve()
        gen.write_ust(self.NOTES, str(folder / "Song.ust"), 4.0, tempo=120.0)
        self.write_ustx(folder, 0.0)
        tlq.write_tlpx(self.NOTES, folder / "Song.tlpx", 120.0,
                       pitch=tlq.pitch_lines(self.NOTES, self.sung(0.6), gen.FRAME_SEC, 960.0))
        state = {"name": "Song", "folder": str(folder)}
        if marks:
            state["pitch"] = cover_steps.pitch_marks(folder, "Song")
        mc.write_state(folder, state)
        return folder

    def apply(self, folder):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            written = cover_steps.apply(folder, prefer="ustx")
        return [path.name for path in written], said.getvalue()

    def test_new_cover_has_no_edits(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.cover(root, marks=True)
            written, said = self.apply(folder)
            self.assertEqual(written, [], said)
            self.assertIn("no changes", said)
            self.assertFalse((folder / "backup").exists())

    def test_pitch_drawn_by_hand_is_copied(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.cover(root, marks=True)
            self.write_ustx(folder, -0.8)                                  # the note redrawn in OpenUTAU
            written, said = self.apply(folder)
            self.assertEqual(written, ["Song.tlpx"], said)
            self.assertIn("pitch only", said)
            self.assertTrue((folder / "backup").is_dir())
            self.assertEqual(self.apply(folder)[0], [])                    # now the two hold the same again

    def test_cover_made_before_the_marks_is_compared_as_before(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.cover(root, marks=False)
            self.assertEqual(self.apply(folder)[0], ["Song.tlpx"])
            self.assertEqual(sorted(mc.read_state(folder)["pitch"]["main"]), ["tlpx", "ustx"])
            self.assertEqual(self.apply(folder)[0], [])


class MixParts(unittest.TestCase):
    """Next to a cover's mix: its two halves on their own - the vocals as mixed, and the instrumental."""

    def test_cover_is_mixed_with_its_two_halves_next_to_it(self):
        commands = []
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            state = {"name": "A - B", "folder": str(folder), "instrumental": str(folder / "instrumental.wav"),
                     "analysed_vocal": str(folder / "vocals.wav"), "offset": 0.0, "reference_offset": 1.5}
            with mock.patch.object(mc.subprocess, "run", lambda command, check: commands.append(command)), \
                    contextlib.redirect_stdout(io.StringIO()) as said:
                mc.mix(state, [folder / "Export" / "A - B_vocal.wav"])
        option = lambda name: commands[0][commands[0].index(name) + 1]
        self.assertEqual(option("--out"), str(folder / "A - B (cover).wav"))
        self.assertEqual(option("--out-vocal"), str(folder / "A - B (cover vocals).wav"))
        self.assertEqual(option("--out-backing"), str(folder / "A - B (cover instrumental).wav"))
        self.assertIn("A - B (cover vocals)", said.getvalue())
        self.assertIn("A - B (cover instrumental)", said.getvalue())

    def test_cover_without_an_instrumental_is_not_mixed(self):
        with mock.patch.object(mc.subprocess, "run", side_effect=AssertionError("nothing to run")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mc.mix({"name": "A - B", "folder": "x", "instrumental": None}, ["vocal.wav"]), "vocal.wav")

    def mixed(self, folder, *options):
        """mix_cover.py on a short tone over a bed of noise: {file written: its samples as 16-bit numbers}."""
        import soundfile as sf
        import mix_cover
        rate = mix_cover.RATE
        t = np.arange(int(1.2 * rate)) / rate
        vocal = 0.3 * np.sin(2 * np.pi * 330.0 * t) * ((t > 0.2) & (t < 0.9))
        backing = 0.2 * np.random.default_rng(3).standard_normal((2 * rate, 2))
        sf.write(str(folder / "vocal.wav"), vocal, rate, subtype="FLOAT")
        sf.write(str(folder / "backing.wav"), backing, rate, subtype="FLOAT")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mix_cover.main(["--vocal", str(folder / "vocal.wav"), "--backing", str(folder / "backing.wav"),
                                             "--out", str(folder / "mix.wav"), "--offset=0.5", *options]), 0)
        return {path.name: sf.read(str(path), dtype="int16")[0].astype(int)
                for path in folder.glob("*.wav") if path.name not in ("vocal.wav", "backing.wav")}

    @unittest.skipUnless(importlib.util.find_spec("librosa") is not None, "needs librosa")
    def test_the_two_halves_played_together_are_the_mix(self):
        import mix_cover
        with tempfile.TemporaryDirectory() as plain, tempfile.TemporaryDirectory() as parted:
            only = self.mixed(Path(plain))
            files = self.mixed(Path(parted), "--out-vocal", str(Path(parted) / "vocals.wav"),
                               "--out-backing", str(Path(parted) / "instrumental.wav"))
        self.assertEqual(sorted(only), ["mix.wav"])
        self.assertEqual(sorted(files), ["instrumental.wav", "mix.wav", "vocals.wav"])
        mix, vocals, backing = files["mix.wav"], files["vocals.wav"], files["instrumental.wav"]
        self.assertTrue(np.array_equal(mix, only["mix.wav"]))                # the mix is the same with or without them
        self.assertEqual((vocals.shape, backing.shape), (mix.shape, mix.shape))
        self.assertLessEqual(np.abs(vocals + backing - mix).max(), 2)        # (each file is rounded to 16 bits)
        start = int(0.5 * mix_cover.RATE)                                    # where the vocal file begins
        self.assertEqual(np.abs(vocals[:start]).max(), 0)
        self.assertGreater(np.abs(vocals[start:]).max(), 1000)
        self.assertTrue(np.array_equal(backing[:start], mix[:start]))
        self.assertGreater(np.abs(backing[start:] - mix[start:]).max(), 1000)

    @unittest.skipUnless(importlib.util.find_spec("librosa") is not None, "needs librosa")
    def test_part_that_would_clip_on_its_own_brings_both_down(self):
        import mix_cover
        quiet, loud = np.array([0.2, -0.4]), np.array([1.0, -3.0])
        self.assertEqual(mix_cover.alone_gain(0.25, quiet, loud), 0.25)      # 0.75 at its loudest: as in the mix
        self.assertAlmostEqual(mix_cover.alone_gain(0.5, quiet, loud) * 3.0, mix_cover.CEILING)


if __name__ == "__main__":
    unittest.main()
