"""Make covers of several songs in one go.

    python make_covers.py songs.txt                 (one song per line)
    python make_covers.py LINK LINK LINK ...
    python make_covers.py songs.txt --render        (then render, export and mix them one by one)

songs.txt has one song per line: a YouTube link (or an audio file), optionally followed by
the title and artist when the video's own details are not right:

    https://www.youtube.com/watch?v=...
    https://www.youtube.com/watch?v=... | Song Title | Artist
    # lines starting with # are skipped

Every project is made first - download, vocals/instrumental split, lyrics, notes; a few
minutes per song - each in covers/<Artist - Song>/. Only the given links are used (no
YouTube search) unless you pass --search. Then render_covers.py (or --render) opens them one
by one in the editor; you press Export, and each export is mixed into "<name> (cover).mp3".
"""

#ai be explaining everything like it's a test

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

#import stuff

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_cover as mc  # noqa: E402

#it's getting the path and then adding a import and giving it a nickname?


def read_songs(items):
    """[(source, title, artist)] from links, files and song-list text files."""
    songs = []
    for item in items:
        path = Path(item).expanduser()
        if not re.match(r"https?://", item) and path.suffix.lower() == ".txt" and path.exists():
            lines = mc.read_text(path).splitlines()
        else:
            lines = [item]
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split("|")]
            songs.append((parts[0], parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""))
    return songs

#ah yes the function name is read songs i wonder what it does
#jk it's getting the url and then test file else uhhhh 

#it's doing some shit then making sure # doesn't get read in notepad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("songs", nargs="+", help="links, audio files, or text files with one song per line")
    parser.add_argument("--app", choices=("tunelab", "openutau"), default="tunelab", help="editor (default: tunelab)")
    parser.add_argument("--steps", type=int, default=47,
                        help="DiffSinger sampling steps for TuneLab Q projects (default 47; more = cleaner, slower)")
    parser.add_argument("--language", default="en", help="language of the songs (default: en)")
    parser.add_argument("--voice-range", default=None, metavar="MODE",
                        help="register: vocals (default, as the original vocals), or gendered pitch: female, male, "
                             "neutral, high, deep, F3-E5, voice (voice_ranges.txt); off = no change")
    parser.add_argument("--search", action="store_true",
                        help="let make_cover search YouTube for an acapella/instrumental (default: split the song)")
    parser.add_argument("--layers", choices=("auto", "on", "off"), default="auto",
                        help="second voices (harmonies, humming, talking) on vocal tracks of their own; "
                             "auto = when the separation model is installed")
    parser.add_argument("--render", action="store_true", help="when all are made, render/export/mix them one by one")
    args = parser.parse_args(argv)

    #pretty sure this is the argument section for terminals if ya even know what that is

    songs = read_songs(args.songs)
    if not songs:
        print("No songs given.")
        return 1
    print(f"Making {len(songs)} cover project(s).\n")
    results = []
    for number, (source, title, artist) in enumerate(songs, 1):
        print("#" * 70 + f"\n# {number}/{len(songs)}: {title or source}\n" + "#" * 70, flush=True)
        command = [sys.executable, str(HERE / "make_cover.py"), "--song", source, "--yes", "--no-wait",
                   "--app", args.app, "--language", args.language]
        if args.app == "tunelab" and args.steps:
            command += ["--steps", str(args.steps)]
        if args.voice_range:
            command += ["--voice-range", args.voice_range]
        if not args.search:
            command.append("--no-search")
        command += ["--layers", args.layers]
        if title:
            command += ["--title", title]
        if artist:
            command += ["--artist", artist]
        started, folder = time.time(), None
        # The lines are read as UTF-8, so the child must write UTF-8 (the .bat files set this as well):
        # else a cover folder with letters outside ASCII in its name is not found again for rendering.
        #okay bro just wrote my explaination BRUH 
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", cwd=str(HERE),
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        for line in process.stdout:
            print(line, end="", flush=True)
            found = re.match(r"\s*Cover folder:\s*(.+)$", line)
            if found:
                folder = found.group(1).strip()
        code = process.wait()
        results.append((title or source, folder, code, time.time() - started))
        print()
        #im so glad im getting better at python cause i somewhat understand this
    #ai slopy topy

    print("=" * 70)
    for name, folder, code, seconds in results:
        state = "ready" if code == 0 else f"FAILED (exit {code})"
        print(f"  {state:18s} {Path(folder).name if folder else name}   ({seconds / 60:.1f} min)")
    print("=" * 70)
    made = [folder for _, folder, code, _ in results if code == 0 and folder]
    if args.render and made:
        print("\nNow rendering them one by one.\n", flush=True)
        return subprocess.call([sys.executable, str(HERE / "render_covers.py"), *made], cwd=str(HERE))
    if made:
        print("Next: render_covers.bat opens them one by one; press Export in the editor for each.")
    return 0 if len(made) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
