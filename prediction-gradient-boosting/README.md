# LightGBM Gradient Boosting

## Overview

This folder contains a LightGBM gradient-boosting classifier for brain wave (EEG) data classification to predict
drone commands. The notebook has its own data loading, independent of the GaussianNB notebooks, and trains one model
for all participants.

### Files

- **lightgbm_train.ipynb**: Jupyter notebook for training the model with EEG data. Each section is a code cell followed
  by a note on what was done, how, and what came out.
- **output/lightgbm_trained.txt**: Trained model file (generated after training), in LightGBM's text format
- **output/lightgbm_trained.json**: Feature names, class order and the evaluation results of the run
- **output/lightgbm_heldout_files.txt / .json**: The model of the held-out files split, trained without the 20 % of recordings
  listed in **output/heldout_recordings.txt**; replaying one of those in the GUI is a demo on data the model never saw
- **lightgbm_inference.py**: The notebook's filtering, screening and features as an importable module, plus the
  `LightGBMDecoder` the Avatar GUI calls (a test checks it gives the same features as the notebook cell)
- **README.md**: This documentation file

## How It Works

1. **Data loading**: every 16-channel (125 Hz) OpenBCI recording under `Data_clean` is read, band-passed to 1-45 Hz
   and cut into 2 s windows (one every second). A channel that is flat for the whole recording is set to NaN, which
   LightGBM treats as a missing value; a window with an electrode pop (> 300 µV) or a momentary flat line is dropped.
2. **Labels** come from the folder names, with the same keyword matcher as the GaussianNB notebook.
3. **Features** (352 per window): log band power per channel in five bands (80), and the log-covariance between
   channels on the 1-45 Hz signal and on the 8-30 Hz band (2 x 136).
4. **Model**: `lgb.LGBMClassifier`, 300 rounds of 31-leaf trees, learning rate 0.05, 80 % row and feature subsampling.
5. **Evaluation**: a random 80/20 split of the windows, then a held-out files split (whole recordings) and a 5-fold
   held-out subjects split (whole participants), with a classification report and confusion matrices.
6. **Live prediction**: a decoder that keeps the last 4 s of the stream, filters, screens and featurises the last 2 s
   exactly as in training, and averages the class probabilities of the last 5 windows before choosing the command.
   It is fed either by a replayed recording or by a BrainFlow board (the Cyton + Daisy headset, or BrainFlow's
   synthetic board for a dry run), the same library the Avatar GUI uses.

## Results (run of 21 November 2026)

| split | accuracy | meaning |
|---|---|---|
| chance | 0.17 | guessing |
| row split (80/20, random windows) | 0.89 | windows of one recording on both sides |
| held-out files | 0.68 | a new recording from a known person |
| held-out subjects (5-fold) | 0.18 | a person never recorded: at chance |

The log-covariance features carry 86 % of the model's gain.

## Usage

```powershell
cd prediction-gradient-boosting
..\ai_env_3.12\Scripts\python.exe -m pip install lightgbm
..\ai_env_3.12\Scripts\jupyter-lab.exe lightgbm_train.ipynb
```

Set `EEG_DATA_ROOT` (or edit `directory_path` in the notebook) to the brain wave data location. The notebook reads
the recordings every time; a full run takes about two minutes. Environment: the repository's `ai_env_3.12`
(Python 3.12, LightGBM 4.7, scikit-learn 1.9, SciPy 1.18, BrainFlow).

## In the Avatar GUI

`GUI5.py` has a **LightGBM** button next to the other models (ReadBrain.qml). Its route, `run_lightgbm`, does what the
notebook does and nothing more: one capture of 4 s per "Read my mind" press is filtered, cut into three 2 s windows one
second apart, each window is screened with the notebook's rule (a dead channel becomes NaN; a window with a sample
over 300 µV or a flat line is dropped), the survivors are featurised, their class probabilities averaged, and the
command returned with its confidence. The capture-level quality gate of the GaussianNB routes is **not** used on this
route, because the notebook has none; a capture in which no window passes the screen is withheld with that reason
(shown as "Model screen" / WITHHELD in the predictions table). The status line reads
`Decoded as in the notebook: 3/3 windows passed the model's screen (no capture gate)` and the log line
`LightGBM: forward (confidence 0.95, 3/3 windows usable; backward 0.01, ...)`. "Execute" then queues the command for
the drone, as for every model. The three data sources work:

| source | what happens |
|---|---|
| Replay Recording | each press takes the next 4 s of the chosen `Data_clean` file; the command is marked "replay of <file>" |
| Synthetic Data | BrainFlow's synthetic board, decimated to 125 Hz and scaled into EEG range, decoded and marked synthetic (its commands mean nothing) |
| Live | the Cyton + Daisy headset through BrainFlow, see below |

The GUI loads `output/lightgbm_trained.txt` (trained on every recording). For a replay demo on data the model never
saw, start the GUI with `AVATAR_LIGHTGBM_MODEL=lightgbm_heldout_files` and replay a file from
`output/heldout_recordings.txt`. The route is covered by `prediction-gaussiannb/tests/test_gui_lightgbm_route.py`
(stubbed Qt and BrainFlow, replay and synthetic modes, feature parity with the notebook):

```powershell
cd ..
.\ai_env_3.12\Scripts\python.exe -m pytest prediction-gaussiannb\tests\test_gui_lightgbm_route.py -q
```

### Live recording

With the headset, choose Live, select LightGBM and press "Read my mind". The GUI opens the board through BrainFlow,
streams for 6 s, keeps the last 4 s and decodes it exactly as the notebook's `run_board` would: the only check is the
model's window screen, so an electrode pop drops a window and a capture with no usable window is withheld. Packet
gaps, line noise and railed channels are not checked on this route (the other models' quality gate does that); watch
the "windows usable" count in the log, and the OpenBCI GUI's impedance view before the session. Two things decide
whether the live result is any good:

1. **The person must be in the training data.** The model is global, with no per-user calibration step. For a new
   user, record them with the GUI (Live mode writes OpenBCI exports), put the files under `Data_clean/<group>/<person>/<command>/`,
   re-run `lightgbm_train.ipynb`, and restart the GUI so it loads the new `output/lightgbm_trained.txt`. Without that,
   expect chance (the held-out subjects result).
2. **Same montage, same session conditions.** 16 channels at 125 Hz with the electrodes where they were during
   recording. A session on another day gives less than the 0.68 held-out files number; how much less is not measured.

## Demo during a presentation

Run the notebook top to bottom before the talk (two minutes), so the data, the model and the live functions are in
memory. Then, in the last section:

1. **Replay (no headset).** Run the Demo 1 cell. It picks a recording from the held-out files, prints its true command,
   and decodes it one second per second with the model that never saw it. The first three seconds say "warming up",
   then the vote fills and the command settles. To replay another recording, call
   `replay(demo_file, file_model.booster_)` with any path from `src_files[file_test_idx]`, or any `.txt` under
   `Data_clean` (those were seen in training, so say so).
2. **Synthetic board (no headset, shows the plumbing).** Set `RUN_BOARD = True` and `BOARD_ID = -1` in the Demo 2 cell
   and run it: BrainFlow streams a synthetic signal and the decoder prints a command every second. The commands mean
   nothing here; the point is that the same code runs on a live stream.
3. **Headset.** Plug in the Cyton + Daisy dongle, set `BOARD_ID = 2`, run the Demo 2 cell. The serial port is detected
   automatically; if not, pass `serial_port="COM3"` (the port from Device Manager) to `run_board`. The person wearing the
   headset must be one whose recordings are in the training data, otherwise the output is at chance.

What to say while it runs: the line shows the command, the confidence (the averaged probability of the winning class)
and how many windows the vote rests on; a change of command takes a few seconds because five windows vote.
