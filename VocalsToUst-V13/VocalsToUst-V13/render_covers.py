"""Render, export and mix covers one after another.

    python render_covers.py                         (every cover that is not mixed yet)
    python render_covers.py "covers\\Artist - Song" ...
    python render_covers.py --list                  (only show which covers are done)

For each cover the project opens in its editor (TuneLab Q or OpenUTAU). Wait until the
whole song is rendered and press Export there (name, folder and track are filled in); the
export is picked up, checked for unrendered parts and mixed into "<name> (cover).mp3".
Then the next cover opens. Ctrl+C skips the current one; Ctrl+C twice quickly stops.

TuneLab Q holds one project at a time: opening the next one replaces the open project, so
save anything you changed there before going on.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_cover as mc  # noqa: E402


def cover_status(folder):
    """(state dict, 'mixed' | 'to do' | 'broken')."""
    state = mc.read_state(folder)
    if not state or not state.get("project") or not Path(state["project"]).exists():
        return state, "broken"
    project = Path(state["project"])
    name = state.get("name") or Path(folder).name
    # The mix is an .mp3, or only a .wav on a PC without ffmpeg.
    mixes = [Path(folder) / f"{name} (cover){ending}" for ending in (".mp3", ".wav")]
    mixed = next((mix for mix in mixes if mix.exists()), None)
    if mixed is not None and mixed.stat().st_mtime >= project.stat().st_mtime:
        return state, "mixed"
    return state, "to do"


def all_covers():
    root = HERE / "covers"
    folders = [p for p in root.iterdir() if (p / "cover.json").exists()] if root.is_dir() else []
    return sorted(folders, key=lambda p: (mc.read_state(p).get("opened_at") or 0, p.name))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", help="cover folders (default: every cover in covers\\ not mixed yet)")
    parser.add_argument("--list", action="store_true", help="only list the covers and whether they are mixed")
    parser.add_argument("--again", action="store_true", help="also covers that are mixed already")
    args = parser.parse_args(argv)

    folders = [Path(f).expanduser().resolve() for f in args.folders] or all_covers()
    if args.list:
        for folder in folders:
            print(f"  {cover_status(folder)[1]:7s} {folder.name}")
        return 0
    todo = []
    for folder in folders:
        state, status = cover_status(folder)
        if status == "broken":
            print(f"  skipped {folder.name}: no cover.json or project (make it again with make_cover).")
        elif status == "to do" or args.again or args.folders:
            todo.append((folder, state))
    if not todo:
        print("Nothing to render: every cover is mixed. (--again does them anyway.)")
        return 0
    print(f"{len(todo)} cover(s) to render: " + ", ".join(f.name for f, _ in todo) + "\n")

    done, failed = [], []
    for number, (folder, state) in enumerate(todo, 1):
        print("=" * 70 + f"\n{number}/{len(todo)}: {folder.name}\n" + "=" * 70, flush=True)
        since = time.time()
        app = state.get("app") or ("tunelab" if state["project"].lower().endswith(".tlpx") else "openutau")
        for line in mc.open_project(app, state["project"]):
            print(line)
        state["opened_at"] = since
        mc.write_state(folder, state)
        try:
            vocal = mc.wait_for_export(folder, since, state)
        except KeyboardInterrupt:
            print("\nSkipped. (Press Ctrl+C again within 3 seconds to stop altogether.)")
            try:
                time.sleep(3)
            except KeyboardInterrupt:
                break
            continue
        try:
            result = mc.mix(state, vocal)
        except Exception as exc:                 # one cover that cannot be mixed does not stop the others
            print(f"\nCould not mix {folder.name} ({type(exc).__name__}: {exc}).\n"
                  "Going on with the next cover; mix this one later with step5_mix.bat.\n", flush=True)
            failed.append(folder.name)
            continue
        print(f"\nDone: {result}\n", flush=True)
        done.append(result)

    print("=" * 70)
    print(f"{len(done)} of {len(todo)} cover(s) mixed:")
    for result in done:
        print(f"    {result}")
    if failed:
        print("Not mixed (see the messages above): " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
