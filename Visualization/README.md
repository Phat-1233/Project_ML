# Visualization: rendering the mixup video

The video is built with **Manim**. It has 14 scenes (00–13) and 5 short chapter transitions, about
10 minutes in total. All images and numbers the scenes need are packaged in `assets/`, so rendering does
not need any dataset, model checkpoint or training.

## 1. Setup (Windows)

Requirements: Python ≥ 3.11, LaTeX with `dvisvgm` on the `PATH` (for formulas) and the Arial font.
Run every command below in PowerShell from the **repository root** (the folder that contains `Visualization/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Visualization\requirements.txt
```

## 2. Render the full video (no voiceover, no subtitles)

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality production
```

The first command renders every scene and chapter; the second joins them into
`Visualization/media/mixup_production.mp4` (1920×1080, 30 fps).
For a quick draft, use `--quality preview` in **both** commands (854×480, 15 fps, output `mixup_preview.mp4`).
Add `--force` to the second command to overwrite an existing video.

## 3. Render one part

```powershell
# one scene (0–13)
.\.venv\Scripts\python.exe Visualization\render.py --scene 12 --quality production --no-voiceover --no-subtitles
# one chapter transition (1–5), or all five
.\.venv\Scripts\python.exe Visualization\render.py --chapter 3 --quality preview --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\render.py --chapters --quality preview --no-voiceover --no-subtitles
# only the last frame, to check the layout
.\.venv\Scripts\python.exe Visualization\render.py --scene 5 --quality preview --no-voiceover --no-subtitles --still
```

After re-rendering a scene, run the combine command of Sec. 2 again at the same quality, with `--force`.

## 4. Render with voiceover and subtitles

This mode needs the English voiceover cache in `Visualization/assets/voiceover_en/` and the local tools
`tools/combine_preview.py`, `tools/prepare_voiceover.py`, `tools/prepare_captions.py`. These are ignored
by Git, so a fresh clone does not have them. With them in place:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production --voiceover --subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_preview.py --quality production
```

Output: `Visualization/media/english/mixup_english_production.mp4`, with `.srt` and `.vtt` subtitle files
next to it. `--subtitles` burns the subtitles into the frames.

To create the voiceover cache from scratch (needs Internet for the TTS service):

```powershell
.\.venv\Scripts\python.exe -m pip install edge-tts
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py
```

## 5. Scenes

| Scene | File                               | Content                                                                           |
| ----- | ---------------------------------- | --------------------------------------------------------------------------------- |
| 00    | `scene00_introduction.py`        | Predictions on an original and a mixed image; sets up the problem mixup addresses |
| 01    | `scene01_erm.py`                 | Empirical Risk Minimization (ERM)                                                 |
| 02    | `scene02_erm_limits.py`          | Limits of ERM                                                                     |
| 03    | `scene03_augmentation.py`        | Data augmentation                                                                 |
| 04    | `scene04_mixup_intro.py`         | The idea of mixup                                                                 |
| 05    | `scene05_input_interpolation.py` | Mixing input images                                                               |
| 06    | `scene06_label_interpolation.py` | Mixing labels                                                                     |
| 07    | `scene07_regularization.py`      | mixup as regularization                                                           |
| 08    | `scene08_prediction_behavior.py` | Prediction behaviour on interpolated images                                       |
| 09    | `scene09_generalization.py`      | Training error, test error and the generalization gap                             |
| 10    | `scene10_experiments.py`         | Our CIFAR reproduction results                                                    |
| 11    | `scene11_evidence.py`            | Evidence from Figure 2 of the paper                                               |
| 12    | `scene12_memorization.py`        | Memorization of corrupted labels                                                  |
| 13    | `scene13_conclusion.py`          | Conclusion and end card                                                           |

Other files: `render.py` (entry point), `chapter_transitions.py` (chapter scenes), `mixup_visuals/`
(shared drawing, data and timing code), `scripts/` (English script and timeline), `voiceover.json`
(voice settings), `tools/combine_video.py` (joins the clips).
