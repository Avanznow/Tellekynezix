# Remove 8-Channel Recordings

Author: Usama Hashmi (SE 640, P01)

Some teams recorded brainwaves with the OpenBCI GUI in **8-EEG-sensor mode** instead of
the **16-channel** Cyton + Daisy mode. `remove8channel.py` walks a dataset folder and
**all of its subfolders** and takes those 8-channel recordings out of the dataset.

## How a file is classified
Only `.txt` and `.csv` recordings are inspected, and only their header (first 50 lines):
1. `%Number of channels = 8` (OpenBCI GUI header) → 8-channel
2. otherwise, a header row listing `EXG Channel 0 … EXG Channel 7` → 8-channel
3. no channel information → **left in place** and listed in the report for review

## Safe by default
- 8-channel files are **moved** to `<dataset>_removed_8channel_<timestamp>/`, next to the
  dataset, keeping their subfolder layout. Nothing is lost if a file was misclassified.
- The report (`remove-8channel-Report.txt`) is written **inside that quarantine folder**, so it
  never ends up in the dataset where the shuffler or training code would read it.
- No permission changes are made to the dataset.

## Usage
GUI: **File Shuffler** tab → **Remove 8 Channel** → choose the dataset folder.

Command line:
```bash
python remove8channel.py data --dry-run   # preview: list what would be removed
python remove8channel.py data             # move 8-channel files to quarantine
python remove8channel.py data --delete    # delete permanently
```

## Tests
```bash
python -m unittest test_remove8channel.py -v
```
Covers nested folders, OpenBCI `.txt` and `.csv` exports, files with no channel info,
non-recording files, preview mode, permanent delete, and running twice.
