# Scene 11 — simultaneous Figure 2 comparison

Scene 11 now uses a fixed pair of compact graphs from the opening. Changes in emphasis guide the viewer through the miss-rate comparison, input-gradient comparison and joint conclusion. Animation follows the existing 23.472-second English recording. The scene lasts 24.2 seconds, including the existing transition to Scene 12 at 23.6–24.2 seconds.

## Visual behavior

- Fade both complete charts, their short definitions, headline and source into view together in 0.6 seconds.
- Keep the panels at x=-3.35/+3.35 with 5.35-unit x axes and aligned baselines. Preserve the original miss-rate scale 0–50% and gradient-norm scale 0–0.5.
- Reveal markers and guides directly at lambda 0.50. Keep all plotted data and annotation coordinates fixed.
- During each analysis, reduce only the other panel's curves to 55% opacity. Keep axes, titles, values and already shown results readable.
- Display the ERM/Mixup midpoint values and relative reduction. Remove the separate absolute-reduction detail row from the scene.
- Restore both curves for “More stable behavior between training samples”, retain the source and results through speech, and hold the conclusion until the 0.6-second Cat/Dog handoff.

The final Cat/Dog cards preserve Scene 12's incoming geometry; they do not restore the removed interpolation or Frog prediction examples.

## Narration and numerical source

The narration contains 47 whitespace-separated words. It reads only the relative reductions; the chart labels carry the individual values and the short definition of a prediction miss stays on screen. The existing English WAV is reused unchanged at its measured 23.472-second duration. No new speech synthesis, audio trimming or speed adjustment is needed.

> On CIFAR-10, these experiments compare ERM and Mixup between training samples.
>
> At lambda equals 0.5, predictions outside the two source classes are approximately 63 percent less frequent.
>
> The loss gradient norm also decreases by approximately 78 percent.
>
> Together, these results support more stable behavior between training samples.

The existing `assets/results/figure2_paper/figure2_curves.csv`, `metadata.json`, local paper PDF and extraction method remain the numerical source. All 84 original vector vertices are retained. The curves are straight-segment reconstructions of the published PDF, not raw author measurements or a new model run. Source text and “Approx. digitized from Fig. 2” remain visible with the empirical results.

| At lambda 0.50 | ERM, approximately | Mixup, approximately | Relative reduction |
|---|---:|---:|---:|
| Prediction miss rate | 16.5% | 6.0% | 63.429401%, displayed/read as 63% |
| Input loss gradient norm | 0.177 | 0.038 | 78.338850%, displayed/read as 78% |

All displayed reductions and numerical speech cues derive from full-precision midpoint interpolation of the plotted segments. The comparison supports the local interpretation at the sampled intermediate points; it does not establish universally lower gradients or guaranteed generalization.

## Timing and preservation

Actual effect onsets resolve against genuine WordBoundary events from the existing English WAV. The voice remains AndrewMultilingualNeural at the common +10% rate, +0Hz pitch and +0% volume. The eight effect cues match the spoken phrases; fixed storyboard windows do not override the recording.

| Measured onset | Effect cue |
|---|---|
| 0.079541s | “On CIFAR-10”: both complete graphs enter together. |
| 6.022708s | “At lambda equals 0.5”: focus miss rate and reveal its fixed midpoint probe. |
| 8.659083s | “predictions outside the two source classes”: reveal both miss-rate values. |
| 10.943166s | “approximately 63 percent”: reveal the relative miss-rate reduction. |
| 14.284083s | “The loss gradient norm”: transfer focus and reveal the gradient comparison. |
| 16.795458s | “approximately 78 percent”: reveal the gradient reduction. |
| 18.852291s | “Together, these results support”: restore both sets of curves. |
| 20.738625s | “more stable behavior”: reveal the stability takeaway. |

The active cache is `assets/voiceover_en/scene11/ca3159524aed1f8bfb2c333f877d81904aecb895fd5ae4f669b92216486b1250/`. Its WAV SHA256 is `58a0de382b699a47245c914e6de9cbd47ed8d3c263857dacf93d428df4f0d812`.

`tools/prepare_scene11.py` reuses the signed audio cache, allocates 24.2 seconds and records measured synchronization in `scripts/english_sync_11.json` and `data_and_timing.json` beside this report. Speech ends at 23.472 seconds. Both graphs, quantitative results and the conclusion hold for 0.128 seconds before the 0.6-second handoff begins at 23.6 seconds.

Both complete sets of curves finish entering at 0.679541 seconds and remain displayed until 23.6 seconds: approximately 22.920459 seconds, or 94.7% of the scene allocation. The focus effect changes curve opacity without hiding either graph.

The previous repository allocation was 33 seconds. Scene 11 decreases by 8.8 seconds; Scenes 12 and 14 shift 8.8 seconds earlier while retaining their durations and audio. Scene 11 occupies absolute seconds 496–520.2, Scene 12 occupies 520.2–552.2 and Scene 14 occupies 552.2–584.2. The active sequence lasts 584.2 seconds (09:44.2). Scene 10's incoming header/legend and Scene 12's Cat/Dog entry are preserved.

`before_changes.json` in this directory records the pre-edit hashes of 563 existing files, narration text/cache files for all 14 active scenes and the prior timeline. The historical `reports/scene11_redesign/` reports describe the previous design and are retained.

## Validation

The final test run passed **59 tests** in 59.66 seconds, with zero failures, errors or skipped tests. Results are recorded in `final_tests.xml` beside this report.

The checks cover:

- All 84 original PDF vector points, chart scales, source checksums and full-precision midpoint arithmetic.
- Simultaneous graph entry, unchanged panel geometry, fixed lambda 0.50, curve-only dimming to 55%, and retained values/results at normal opacity.
- Genuine signed word alignment for the reused 23.472-second WAV, matching script, subtitles and all eight measured effect onsets.
- Full animation state and clock checks at 15/30 fps with the actual audio and in silent preflight, including the 24.2-second scene end and 23.6–24.2-second handoff.
- Preserved narration, audio/cache files and scene durations for the other 13 active scenes; only downstream absolute offsets change.
- Hash preservation for unrelated pre-existing files and source assets, plus shared English-anchor and pending-audio timeline behavior.

An independent documentation check also verifies that both onset tables match `english_sync_11.json`, the narration matches the data-derived helper and all 13 other scene narration texts remain identical to the baseline.

These checks do not render a scene or still frame and do not constitute a listening or visual review. No new TTS request was needed for the final audio-aligned implementation.
