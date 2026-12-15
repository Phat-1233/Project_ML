# Conclusion numbering — follow-up verification fixes

Conclusion remains Scene 13 and the final scene in the sequence 00–13. This follow-up addresses the two issues discovered while checking the rename: a duplicate header in Scene 11 and a stale source path for the Introduction evidence.

## Scene 11 header lifecycle

`construct()` adds the incoming section header. `_introduce_experiment()` previously created a second header and replaced the attribute without removing the original object. The stale header remained visible through the transition.

The fix removes exactly those two recreation/placement lines. The intro transforms the header already present in the scene, and the outgoing handoff removes that same object. The user's 16-point miss-rate/gradient notes and the rest of the scene are preserved.

## Introduction evidence

The exact original candidate results are present at `Source/results/intro_element/candidates.json`, alongside all 12 pair folders. The active source path is corrected from the obsolete `Source/results/visualization_element/` directory to `Source/results/intro_element/`. The strict original evidence checks remain in place.

The candidate JSON SHA256 is `72810e7e5a0303d6262b6bb28b2ef6267ef14816944e78b4d7a3659633037f85`, matching the archived source digest. The specification and README now identify the current source directory. Historical reports and the bundled asset manifest retain their original bytes. No prediction, image, label or confidence value is substituted or invented.

## Preservation and validation

`before_changes.json` records 592 existing files, the active narration/cache metadata for all 14 scenes and the current timeline before these fixes. Narration, audio, subtitles, durations and absolute offsets remain unchanged. Conclusion retains its 32-second allocation, Scene 11 retains its accepted 23.472-second WAV/24.2-second video, and the complete video remains 584.2 seconds.

Final validation passed:

- **137 distinct regression tests passed**, with 0 failures, 0 errors and 0 skipped, in [`final_regression.xml`](final_regression.xml). The aggregate records the latest actual result per test across the initial run and targeted rechecks; [`regression_validation.json`](regression_validation.json) identifies those source runs and hashes.
- All six final animation-clock checks passed in [`clocks.xml`](clocks.xml): Scene 11 voiced/silent operation and Conclusion's real-track operation at 15/30 fps. The duplicate-header failures are resolved.
- All eight metadata/evidence/preservation checks passed in [`metadata_tests.xml`](metadata_tests.xml), including the strict Introduction evidence checks and Conclusion's unchanged audio/subtitle payloads.
- All 14 narration texts, audio/subtitle payload hashes and the entire timeline match the follow-up baseline. The Scene 11 source change is limited to the two duplicate-header lines; the Introduction source JSON matches its archived digest.

No TTS, render, still frame or listening review was performed.
