"""
Remove 8-channel brainwave recordings from a dataset folder.

Author: Usama Hashmi (SE 640, P01 - "GUI Brainwave Reading: solving a ticket")

Some teams recorded with the OpenBCI GUI in 8-EEG-sensor mode instead of the
16-channel (Cyton + Daisy) mode. Those files must not reach the shuffler or the
training code, so this program walks the folder and every subfolder and takes
the 8-channel recordings out of the dataset.

What changed compared with the previous version:
  * Detection reads only the file header (the first lines), not the whole file,
    and works for OpenBCI GUI .txt files ("%Number of channels = 8") and for
    exports whose header row lists the channels ("EXG Channel 0 ... 7").
  * Only .txt and .csv recordings are inspected; other files are never touched.
  * Files are MOVED to a quarantine folder next to the dataset by default
    (<dataset>_removed_8channel_<timestamp>), keeping their subfolder layout, so
    a mistake can be undone. Permanent deletion is available with --delete.
  * A preview mode (--dry-run) lists what would be removed without changing anything.
  * The report is written into the quarantine folder, outside the dataset, so the
    shuffler and the AI training never mistake the report for a brainwave file.
  * Files whose channel count cannot be determined are left in place and listed
    in the report for a person to check.
  * No permission changes on the dataset (the old version chmod-ed every file).

The GUI (File Shuffler tab -> "Remove 8 Channel") calls file_remover(path),
whose signature is unchanged.

Command line:
    python remove8channel.py <folder> [--dry-run] [--delete]
"""
import argparse
import os
import re
import shutil
from datetime import datetime

RECORDING_EXTENSIONS = (".txt", ".csv")
HEADER_LINES = 50
REMOVE_CHANNELS = 8

_CHANNELS_LINE = re.compile(r"^\s*%\s*Number of channels\s*=\s*(\d+)", re.IGNORECASE)
_EXG_COLUMN = re.compile(r"EXG Channel\s*(\d+)", re.IGNORECASE)


def channel_count(path):
    """Return the number of EEG channels recorded in `path`, or None if unknown."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= HEADER_LINES:
                    break
                m = _CHANNELS_LINE.match(line)
                if m:
                    return int(m.group(1))
                if not line.lstrip().startswith("%"):
                    columns = set(_EXG_COLUMN.findall(line))
                    if columns:
                        return len(columns)
    except OSError:
        return None
    return None


def find_recordings(base_dir):
    """Yield every .txt/.csv recording under base_dir, in a stable order."""
    for root, dirs, files in os.walk(base_dir):
        dirs.sort()
        for name in sorted(files):
            if name.lower().endswith(RECORDING_EXTENSIONS):
                yield os.path.join(root, name)


def scan(base_dir):
    """Classify recordings: returns (eight_channel, unknown, kept) lists of paths."""
    eight, unknown, kept = [], [], []
    for path in find_recordings(base_dir):
        n = channel_count(path)
        if n == REMOVE_CHANNELS:
            eight.append(path)
        elif n is None:
            unknown.append(path)
        else:
            kept.append(path)
    return eight, unknown, kept


def quarantine_dir_for(base_dir, stamp):
    base = os.path.abspath(base_dir).rstrip(os.sep)
    return f"{base}_removed_8channel_{stamp}"


def write_report(report_dir, base_dir, removed, unknown, kept_count, action):
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, "remove-8channel-Report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Report created on: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"Dataset folder: {os.path.abspath(base_dir)}\n")
        f.write(f"Action: {action}\n\n")
        f.write(f"8-channel recordings removed: {len(removed)}\n")
        for p in removed:
            f.write(f"\t{os.path.relpath(p, base_dir)}\n")
        f.write(f"\nRecordings kept (not 8-channel): {kept_count}\n")
        f.write(f"\nChannel count unknown, left in place - please check: {len(unknown)}\n")
        for p in unknown:
            f.write(f"\t{os.path.relpath(p, base_dir)}\n")
    return path


def file_remover(path, dry_run=False, delete=False):
    """
    Remove the 8-channel recordings under `path` (recursively).

    dry_run: only report what would be removed.
    delete:  delete permanently instead of moving to the quarantine folder.
    Returns a summary dict; also prints a readable log (shown in the GUI).
    """
    base_dir = os.path.abspath(path)
    if not os.path.isdir(base_dir):
        print(f"Folder not found: {base_dir}")
        return {"error": "folder not found"}

    eight, unknown, kept = scan(base_dir)
    print(f"Scanned {len(eight) + len(unknown) + len(kept)} recording(s) in {base_dir}")
    print(f"  16-channel / other (kept): {len(kept)}")
    print(f"  8-channel (to remove):     {len(eight)}")
    print(f"  unknown channel count:     {len(unknown)}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    quarantine = quarantine_dir_for(base_dir, stamp)
    removed, errors = [], []

    if dry_run:
        for p in eight:
            print(f"  would remove: {os.path.relpath(p, base_dir)}")
        print("Preview only - no files were changed.")
        return {"eight_channel": eight, "unknown": unknown, "kept": len(kept),
                "removed": [], "quarantine": None, "report": None}

    for p in eight:
        rel = os.path.relpath(p, base_dir)
        try:
            if delete:
                os.remove(p)
            else:
                target = os.path.join(quarantine, rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.move(p, target)
            removed.append(p)
            print(f"  removed: {rel}")
        except OSError as e:
            errors.append((p, str(e)))
            print(f"  could not remove {rel}: {e}")

    action = "deleted permanently" if delete else f"moved to {quarantine}"
    report_dir = quarantine if (removed or unknown) else None
    report = None
    if report_dir:
        report = write_report(report_dir, base_dir, removed, unknown, len(kept), action)
        print(f"Report saved as: {report}")
    if removed and not delete:
        print(f"Removed files were moved to: {quarantine}")
    return {"eight_channel": eight, "unknown": unknown, "kept": len(kept), "removed": removed,
            "errors": errors, "quarantine": quarantine if removed and not delete else None,
            "report": report}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Remove 8-channel OpenBCI recordings from a dataset folder.")
    ap.add_argument("folder", nargs="?", default="data", help="dataset folder (default: data)")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be removed")
    ap.add_argument("--delete", action="store_true", help="delete permanently instead of moving to quarantine")
    args = ap.parse_args(argv)
    file_remover(args.folder, dry_run=args.dry_run, delete=args.delete)


if __name__ == "__main__":
    main()
