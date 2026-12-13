# 🧠 BCI Dataset Augmentation Tool (`opendata.py`)

> Automated data augmentation pipeline for Brain-Computer Interface (BCI) datasets in `brainwaves/` — scaling dataset volume by **60%** with balanced class replication, anonymization via renaming and shuffling, and detailed execution metrics.

---

## ✨ Features

| Capability | Description |
| :--- | :--- |
| **Data Sanitization** | Sequentially renames `.csv` files (such as `1.csv`, `2.csv`) across categories to sanitize identifiers. |
| **Balanced Replication** | Replicates files evenly in batches of **50** per category while tracking usage to avoid premature duplicates before original files are exhausted. |
| **Size Monitoring** | Monitors replicated volume until a **60% increase** over the original dataset size is reached. |
| **Staging & Integration** | Stages files in temporary directories and merges replicated data back into target category folders. |
| **Final Shuffling** | Renames files to a shuffled sequence (such as `renamed_1.csv`, `renamed_2.csv`) for extra ordering anonymization. |
| **Detailed Reporting** | Outputs final dataset size (in GB), replicated file counts per category, and total file count. |

**Target categories:** `forward` · `backward` · `land` · `takeoff` · `right` · `left`

---

## 🚀 Usage

1. Place `opendata.py` inside `Avatar/file-opendata/`.
2. Make sure `brainwaves/` contains session/semester folders (for example, `brainwave_rawdata_spring2024/`) with category subfolders (`forward`, `backward`, `land`, `takeoff`, `right`, `left`) holding `.csv` files.
3. Run the script:

   ```bash
   python opendata.py
   
5. Review console output for completion stats.

The script processes ~4000 original files (~2.2GB compressed) to reach ~3GB total.

## Directory Structure

```
Avatar/file-opendata/
├── opendata.py          # This script
└── brainwaves/          # Input/output directory
    └── brainwave_rawdata_*  # Year/semester dirs
        ├── forward/
        ├── backward/
        ├── land/
        ├── takeoff/
        ├── right/
        └── left/
```

Temporary `tmp_raw_data/` is created and cleaned up automatically.

## Key Logic

- Scans and renames originals to numeric format.
- Replicates until 60% size increase: copies unique files randomly, resetting trackers when needed.
- Moves copies to originals, shuffles/renames everything.
- Handles multiple years of data evenly.

## Important Notes

- **Privacy**: Brainwave data requires authorization before sharing. Do not upload raw files to GitHub.
- **Cleanup for Repo**: After processing, remove `brainwaves/` contents and add `access_data.txt`:
  ```
  GITHUB DOES NOT ALLOW UPLOADING LARGE FILES. 
  TO ACCESS OUR OPEN DATABUCKET THROUGH DELTA LAKE, PLEASE CONTACT US. 
  SOURCE: GitHub Free and Pro: Up to 2 GB
  ```
- **Donation**: This code is contributed to the Avatar Open Source project via pull request.
- **Dependencies**: Standard library only (`os`, `pathlib`, `random`, `shutil`, `re`). No external installs needed.

## Output Example

```
----- Data Generation Complete! -----
Total size of the new dataset: 3.12 GB
Number of replicated files per category:
  - ('brainwave_rawdata_spring2024', 'forward'): 50
  ...
Total number of files in the new dataset: 6400
```
