# English voiceover migration report

> Historical record: scene IDs and paths use the current 00–12 numbering; entries for the removed scene were deleted. Recorded checksums and test outcomes describe the original run, not a new validation.

Status: **incomplete; remaining work is listed explicitly**.
Prepared final-config audio: **12/12**. Final English audiovisual previews: **12/12**.

## Shared configuration

voice: `en-US-AndrewMultilingualNeural`, language: `en-US`, rate: `+10%`, pitch: `+0Hz`, volume: `+0%`.
Configuration: `Visualization/voiceover.json`. Survey details and measured samples: `assets/voiceover_en/rate_survey.json`.

Final selected common rate: **+10%**. Configured common rate: `+10%`.
Reason: Selected one common rate of +10% after measuring +0%, +5%, +10%, +15% and +20% on Scene 01, supplemented by Scenes 06 and 11 at +0% and +5%. Scene 01 measured 33.648, 32.064, 30.864, 29.352 and 28.272 seconds respectively. +10% gives about 157.5 source words per minute on that sample and all thirteen final recordings total 537.624 seconds, fitting the 545-second video budget after redistribution. Faster rates are unnecessary. No individual speech rate or audio time stretching is used. Natural prosody still requires a listening review.
Candidate rates: `+0%`, `+5%`, `+10%`, `+15%`, `+20%`.
Rates with measured current-identity audio: +0%, +5%, +10%, +15%, +20%.
Listening/naturalness are not inferred from measured speed.

| Representative scene | Rate | Actual audio | Target | Words/min | Listening review |
|---|---|---:|---:|---:|---|
| 01 | +0% | 33.648s | 35s | 144.4 | not performed |
| 01 | +5% | 32.064s | 35s | 151.6 | not performed |
| 10 | +0% | 48.792s | 40s | 113.1 | not performed |
| 10 | +5% | 47.592s | 40s | 116.0 | not performed |
| 01 | +10% | 30.864s | 35s | 157.5 | not performed |
| 01 | +15% | 29.352s | 35s | 165.6 | not performed |
| 01 | +20% | 28.272s | 35s | 171.9 | not performed |

## Official narration length before audio

| Scene | Source words | Paragraphs | Target | Allocated video |
|---|---:|---:|---:|---:|
| 01 | 81 | 5 | 35s | 31.000s |
| 02 | 95 | 6 | 45s | 39.000s |
| 03 | 103 | 6 | 45s | 44.000s |
| 04 | 121 | 7 | 45s | 48.000s |
| 05 | 125 | 8 | 45s | 46.000s |
| 06 | 191 | 11 | 69s | 69.000s |
| 07 | 146 | 9 | 60s | 58.000s |
| 08 | 122 | 6 | 45s | 45.000s |
| 09 | 92 | 6 | 35s | 39.000s |
| 10 | 92 | 8 | 40s | 45.000s |
| 11 | 61 | 4 | 25s | 21.000s |
| 12 | 88 | 5 | 30s | 32.000s |

Total official narration: **1317 words**. Exact narration hashes are retained in JSON.

## Measured durations

| Scene | Target | Original English (+0%) | Final audio | Final video (frames/fps) | Video delta | Synchronization |
|---|---:|---:|---:|---:|---:|---|
| 01 | 35.000s | 33.648s | 30.864s | 31.000s | -4.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 02 | 45.000s | 41.400s | 38.136s | 39.000s | -6.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 03 | 45.000s | 47.544s | 43.200s | 44.000s | -1.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 04 | 45.000s | 50.712s | 47.040s | 48.000s | 3.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 05 | 45.000s | unmeasured | 45.600s | 46.000s | 1.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 06 | 69.000s | unmeasured | 67.528s | 69.000s | 0.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 07 | 60.000s | unmeasured | 57.456s | 58.000s | -2.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 08 | 45.000s | unmeasured | 44.832s | 45.000s | 0.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 09 | 35.000s | unmeasured | 38.136s | 39.000s | 4.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 10 | 40.000s | 48.792s | 44.736s | 45.000s | 5.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 11 | 25.000s | unmeasured | 20.904s | 21.000s | -4.000s | metadata/encoded timing passed; visual/listening review recorded separately |
| 12 | 30.000s | unmeasured | 31.128s | 32.000s | 2.000s | metadata/encoded timing passed; visual/listening review recorded separately |

Measured audio (12/12): **509.560s**. Video by encoded frame count (12/12): **517.000s**. Target: **517.000s**.
Standalone video stream duration fields total 516.992s because of fractional-millisecond container rounding; the table uses the actual frame counts divided by 15fps.
Allocated video total: **517.000s**. Course limit: **5–10 minutes**.
Original English duration uses a validated +0% cache or an identity-matched recorded survey, even after the final rate changes.
Measured +0% original-English subtotal (5/12): **222.096s**.
Encoded duration is checked within one frame per scene and the sum of those tolerances for the total; frame counts are checked separately. Fractional-millisecond container rounding is permitted.

## Effect synchronization

All effects are listed with their final English word timestamps. Visual review evidence is recorded separately; no nominal timestamp substitutes for a missing English phrase.

| Scene | Effect | English phrase (occurrence) | Timestamp | Status |
|---|---|---|---:|---|
| 1 | Reveal unseen Cat/Dog inputs and model predictions | unseen data (1) | 4.273s | matched final English word alignment; visual timing review separate |
| 1 | Reveal population and Expected Risk formula | Ideally (1) | 8.102s | matched final English word alignment; visual timing review separate |
| 1 | Pulse complete Expected Risk formula | expected loss (1) | 10.636s | matched final English word alignment; visual timing review separate |
| 1 | Pulse complete Expected Risk formula again | true data distribution (1) | 11.875s | matched final English word alignment; visual timing review separate |
| 1 | Emphasize unknown distribution | But this distribution (1) | 13.466s | matched final English word alignment; visual timing review separate |
| 1 | Sample population into finite Training Set | All we have (1) | 16.148s | matched final English word alignment; visual timing review separate |
| 1 | Recall Expected Risk objective | instead of minimizing (1) | 19.705s | matched final English word alignment; visual timing review separate |
| 1 | Replace Expected Risk by complete Empirical Risk formula | we minimize the average loss (1) | 23.580s | matched final English word alignment; visual timing review separate |
| 1 | Simultaneously pulse Training Set and Empirical Risk | on the training set (1) | 25.250s | matched final English word alignment; visual timing review separate |
| 1 | Reveal final ERM title | Empirical Risk Minimization (1) | 27.636s | matched final English word alignment; visual timing review separate |
| 1 | Color ERM acronym | ERM (1) | 30.023s | matched final English word alignment; visual timing review separate |
| 2 | Open two model panels and decision fields | A high-capacity neural network (1) | 6.739s | matched final English word alignment; visual timing review separate |
| 2 | Verify both models at identical training points | Both make correct predictions (1) | 17.091s | matched final English word alignment; visual timing review separate |
| 2 | Reveal unobserved region, probe path and probability readouts | But between those points (1) | 19.955s | matched final English word alignment; visual timing review separate |
| 2 | Move both probes through smooth and oscillating predictions | One changes its predictions smoothly (1) | 23.148s | matched final English word alignment; visual timing review separate |
| 2 | Emphasize unconstrained region and generalization limitation | That's because ERM (1) | 27.670s | matched final English word alignment; visual timing review separate |
| 2 | Merge panels into question handoff | Low training error (2) | 32.818s | matched final English word alignment; visual timing review separate |
| 3 | Pulse Data Augmentation heading | data augmentation (1) | 2.545s | matched final English word alignment; visual timing review separate |
| 3 | Flip Cat image | flipping (1) | 4.875s | matched final English word alignment; visual timing review separate |
| 3 | Rotate Cat variant | slightly rotating (1) | 5.784s | matched final English word alignment; visual timing review separate |
| 3 | Resize Cat variant | resizing (1) | 7.341s | matched final English word alignment; visual timing review separate |
| 3 | Reveal unchanged Cat label | keep the same label (1) | 10.102s | matched final English word alignment; visual timing review separate |
| 3 | Compare Cat classification and X-ray orientation task | But not every transformation (1) | 11.523s | matched final English word alignment; visual timing review separate |
| 3 | Rotate example images by 180 degrees | Rotating a cat image (1) | 15.193s | matched final English word alignment; visual timing review separate |
| 3 | Reveal accepted Cat outcome | preserve its label (1) | 18.045s | matched final English word alignment; visual timing review separate |
| 3 | Reveal X-ray warning without changing finding label | inappropriate for an X-ray image (1) | 21.114s | matched final English word alignment; visual timing review separate |
| 3 | Reveal Dataset-dependent principle | dataset-dependent (1) | 25.750s | matched final English word alignment; visual timing review separate |
| 3 | Reveal expert icon and transform choices | requires domain expertise (1) | 26.886s | matched final English word alignment; visual timing review separate |
| 3 | Emphasize same-class labels | individual samples (1) | 31.852s | matched final English word alignment; visual timing review separate |
| 3 | Introduce Dog and combination question | combine two samples directly (1) | 41.057s | matched final English word alignment; visual timing review separate |
| 4 | Pulse Mixup heading | called Mixup (1) | 7.648s | matched final English word alignment; visual timing review separate |
| 4 | Reveal blended input | creates new training examples (1) | 11.705s | matched final English word alignment; visual timing review separate |
| 4 | Pulse complete Cat card opacity while blend changes | a cat image (1) | 18.920s | matched final English word alignment; visual timing review separate |
| 4 | Pulse complete Dog card opacity while blend changes | a dog image (1) | 19.591s | matched final English word alignment; visual timing review separate |
| 4 | Reveal label arrows, soft-label bar and Mix inputs + labels | their corresponding labels (1) | 26.693s | matched final English word alignment; visual timing review separate |
| 4 | Reveal image modality | images (1) | 33.102s | matched final English word alignment; visual timing review separate |
| 4 | Reveal audio modality | audio (1) | 33.955s | matched final English word alignment; visual timing review separate |
| 4 | Reveal tabular modality | tabular data (1) | 34.795s | matched final English word alignment; visual timing review separate |
| 4 | Transform and pulse Data-agnostic keyword | data-agnostic (1) | 37.773s | matched final English word alignment; visual timing review separate |
| 4 | Restore diagram and vary interpolation weights | The model learns (1) | 38.989s | matched final English word alignment; visual timing review separate |
| 4 | Restore canonical Scene04 to Scene05 image layout | So how exactly (1) | 44.523s | matched final English word alignment; visual timing review separate |
| 5 | Pulse Cat input card | a cat image (1) | 1.795s | matched final English word alignment; visual timing review separate |
| 5 | Pulse Dog input card | a dog image (1) | 2.591s | matched final English word alignment; visual timing review separate |
| 5 | Write Cat variable x_i | x sub i (1) | 6.023s | matched final English word alignment; visual timing review separate |
| 5 | Write Dog variable x_j | x sub j (1) | 7.205s | matched final English word alignment; visual timing review separate |
| 5 | Reveal interpolated input after source arrows | we'll blend them (1) | 12.023s | matched final English word alignment; visual timing review separate |
| 5 | Write lambda coefficient and its bounds | called lambda (1) | 16.205s | matched final English word alignment; visual timing review separate |
| 5 | Write lambda x_i formula term | first image by lambda (1) | 19.977s | matched final English word alignment; visual timing review separate |
| 5 | Write (1-lambda)x_j formula term | the second by one minus lambda (1) | 21.727s | matched final English word alignment; visual timing review separate |
| 5 | Write addition symbol | then add the results (1) | 23.955s | matched final English word alignment; visual timing review separate |
| 5 | Set lambda, coefficients and image blend to 0.7 | 0.7 (1) | 26.705s | matched final English word alignment; visual timing review separate |
| 5 | Reveal Cat contribution and pulse 0.7x_i | 70 percent (1) | 30.318s | matched final English word alignment; visual timing review separate |
| 5 | Reveal Dog contribution and pulse 0.3x_j | 30 percent (1) | 33.159s | matched final English word alignment; visual timing review separate |
| 5 | Reveal pixel markers and channel calculations | We apply this calculation (1) | 34.966s | matched final English word alignment; visual timing review separate |
| 5 | Pulse RGB channel rows and reveal result | RGB color channel (1) | 38.875s | matched final English word alignment; visual timing review separate |
| 5 | Restore full images and scan mixed pixels for Scene06 handoff | The result (1) | 40.705s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | new image (1) | 1.182s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | Labeling it as a cat (1) | 2.170s | matched final English word alignment; visual timing review separate |
| 6 | Dog contribution highlight / loss of Cat contribution during candidate rejection | information from the dog image (1) | 4.023s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | Labeling it as a dog (1) | 5.864s | matched final English word alignment; visual timing review separate |
| 6 | Dog contribution highlight / loss of Cat contribution during candidate rejection | fail to reflect (1) | 7.216s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | So Mixup combines (1) | 10.102s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | Since CIFAR-10 (1) | 14.011s | matched final English word alignment; visual timing review separate |
| 6 | Ten-class label-vector structure | our label vector has ten elements (1) | 16.705s | matched final English word alignment; visual timing review separate |
| 6 | Numeric lambda/one-minus-lambda formula appears at the actual first lambda=0.7 explanation | With lambda set to 0.7 (1) | 18.739s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | 0.7 to the cat class (1) | 22.091s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | 0.3 to the dog class (1) | 24.136s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | Instead of asking (1) | 28.795s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | The key (1) | 34.341s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | inputs and labels (1) | 35.023s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | mixed using (1) | 36.227s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | exactly the same lambda (1) | 36.943s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | We then train (1) | 38.841s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | The network architecture (1) | 44.000s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | But why choose (1) | 49.295s | matched final English word alignment; visual timing review separate |
| 6 | label/image/soft-target lambda and training beat | Does Mixup always (1) | 51.250s | matched final English word alignment; visual timing review separate |
| 6 | Preserve original final frame at 55s; fade yellow Why lambda question, replace label interpolation formula with Beta and show Random Sampling | In practice, lambda is not fixed (1) | 55.091s | matched final English word alignment; visual timing review separate |
| 6 | Sample ten Beta(1,1) lambda values with seed 11; slider value, marker and Mixup pixels share the tracker | randomly sampled (1) | 59.034s | matched final English word alignment; visual timing review separate |
| 6 | Highlight alpha, show Controlling Mixup Strength and alpha=0.2, clear previous sample dots; draw ten seeded samples with fading history | By adjusting the hyperparameter alpha (1) | 61.763s | matched final English word alignment; visual timing review separate |
| 6 | Switch alpha to 8 on the same slider, clear alpha=0.2 dots, draw ten seeded samples and update Mixup pixels | we can control (1) | 63.899s | matched final English word alignment; visual timing review separate |
| 6 | At the measured audio end, fade sampling content and morph the two original images into A/Cat and B/Dog through shared regularization_handoff, no intermediate data points | between data samples (1) | 66.081s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | Suppose we have (1) | 6.500s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | With ERM (1) | 9.227s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | Many different prediction functions (1) | 13.852s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | Mixup addresses this problem (1) | 20.250s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | Now, the model (1) | 26.466s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | Prediction functions that fluctuate (1) | 33.045s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | By minimizing this loss (1) | 38.716s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | This indirectly controls (1) | 48.205s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | And that's how (1) | 54.182s | matched final English word alignment; visual timing review separate |
| 8 | ERM curves, intermediate targets, CE loss and regularization beat | form of regularization (1) | 55.761s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | Consider two neural networks (1) | 3.841s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | As we move (1) | 10.216s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | to one in class B (1) | 11.864s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | even predicting a class (1) | 16.955s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | In contrast (1) | 20.250s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | more smoothly (1) | 26.932s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | As a result (1) | 29.295s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | In other words (1) | 36.932s | matched final English word alignment; visual timing review separate |
| 9 | paired probability charts, interpolation and stability beat | more consistently (1) | 43.557s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | By encouraging simpler (1) | 3.955s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | limit overfitting (1) | 10.205s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | Unlike L1 or L2 (1) | 13.239s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | Instead, it regularizes (1) | 20.341s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | However, if the mixing (1) | 25.932s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | This gives us an intuition (1) | 32.614s | matched final English word alignment; visual timing review separate |
| 09 | generalization, objectives, underfitting and evidence beat | But do these benefits (1) | 35.477s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | On CIFAR-10 and CIFAR-100 (1) | 6.568s | matched final English word alignment; visual timing review separate |
| 10 | Architecture name highlight on first spoken list occurrence | PreAct ResNet-18 (1) | 12.932s | matched final English word alignment; visual timing review separate |
| 10 | Architecture name highlight on first spoken list occurrence | WideResNet (1) | 15.398s | matched final English word alignment; visual timing review separate |
| 10 | Architecture name highlight on first spoken list occurrence | DenseNet (1) | 16.420s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | The models were trained (1) | 17.420s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | Let's look at the CIFAR-10 results (1) | 21.932s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | With PreAct ResNet-18 (1) | 24.398s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | 5.6 (1) | 28.216s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | 4.2 percent (1) | 29.568s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | With WideResNet (1) | 30.989s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | 3.8 (1) | 32.795s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | 2.7 percent (1) | 33.955s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | Similar improvements (1) | 35.500s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | These results show (1) | 38.773s | matched final English word alignment; visual timing review separate |
| 10 | benchmark architectures, numeric pairs and dataset switch | experimental settings studied (1) | 43.045s | matched final English word alignment; visual timing review separate |
| 11 | prediction miss / input gradient qualitative curves | The Mixup model (1) | 4.432s | matched final English word alignment; visual timing review separate |
| 11 | prediction miss / input gradient qualitative curves | It also had smaller loss gradient norms (1) | 9.807s | matched final English word alignment; visual timing review separate |
| 11 | prediction miss / input gradient qualitative curves | These findings support (1) | 14.977s | matched final English word alignment; visual timing review separate |
| 11 | prediction miss / input gradient qualitative curves | between training samples (2) | 19.330s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | Instead of learning (1) | 3.114s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | combinations of them (1) | 7.193s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | By interpolating both inputs and labels (1) | 9.102s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | It can act as an effective regularizer (1) | 18.841s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | And sometimes (1) | 24.000s | matched final English word alignment; visual timing review separate |
| 12 | image combinations, input/label formulas and end card | but the way it sees the data (1) | 29.432s | matched final English word alignment; visual timing review separate |

## Complete English preview

File: `Visualization/media/english/mixup_english_preview.mp4`, with matching `.srt`, `.vtt` and `.combine.json`.
Measured **8175 frames**, **15fps**, **854×480**; video **545.000s** and audio **545.000s**.
H264 picture packets are copied. Rendered audio is padded to each video allocation and encoded as one continuous AAC track; speech pace is unchanged.

## Final English visual review

The recorded evidence covers decoded frames from the final English previews, including captions and phrase-triggered effects. It does not claim complete playback or listening.

| Scene | Visual review | Listening review |
|---|---|---|
| 01 | sampled_frames_reviewed | not performed |
| 02 | sampled_frames_reviewed | not performed |
| 03 | sampled_frames_reviewed | not performed |
| 04 | sampled_frames_reviewed | not performed |
| 05 | sampled_frames_reviewed | not performed |
| 06 | pending | pending |
| 07 | sampled_frames_reviewed | not performed |
| 08 | sampled_frames_reviewed | not performed |
| 09 | sampled_frames_reviewed | not performed |
| 10 | sampled_frames_reviewed | not performed |
| 11 | sampled_frames_reviewed | not performed |
| 12 | sampled_frames_reviewed | not performed |

- Precise sample times and findings: `Visualization/reports/final_visual_review_01_06.json`.
- Precise sample times and findings: `Visualization/reports/final_visual_review_07_12.json`.

Reviewed 24 decoded boundary frames across all twelve scene transitions.
Exact cut times, frame sheets and limitations: `Visualization/reports/final_transition_review.json`.

Final-audio ASR diagnostics for names, numbers and content coverage (not listening approval):

- Scene 10: `assets/voiceover_en/scene10/c786aa1be590f06abfc77a9b9fde391d1922d7d95ca3e70121820bdba876ce65/asr_diagnostic.json`; bound to the final recording by SHA-256.

## Separate silent motion preflight

These are **not final English audiovisual previews**. They do not validate English voiceover, subtitles or word-trigger synchronization.
Rendered: **12/12**; encoded total **499.992s**; frame-count total **500.000s** (7500 frames). Sampled frames reviewed: **89**.

| Scene | Encoded duration | Frames | Audio streams | Sampled frames reviewed |
|---|---:|---:|---:|---:|
| 01 | 34.999s | 525 | 0 | 14 |
| 02 | 44.999s | 675 | 0 | 12 |
| 03 | 44.999s | 675 | 0 | 13 |
| 04 | 45.000s | 675 | 0 | 13 |
| 05 | 44.999s | 675 | 0 | 15 |
| 06 | 49.999s | 750 | 0 | 9 |
| 07 | 59.997s | 900 | 0 | 3 |
| 08 | 45.000s | 675 | 0 | 2 |
| 09 | 35.000s | 525 | 0 | 2 |
| 10 | 39.999s | 600 | 0 | 3 |
| 11 | 25.000s | 375 | 0 | 1 |
| 12 | 30.000s | 450 | 0 | 2 |

## Technical changes

Git status is current state, not proof that all dirty changes were introduced here. Known pre-existing edits are identified and preserved in place.

| File | Status | Already uncommitted before task |
|---|---|---|
| `Visualization/.gitignore` | modified | not recorded |
| `Visualization/README.md` | modified | yes |
| `Visualization/mixup_visuals/captions.py` | modified | not recorded |
| `Visualization/mixup_visuals/narrated_scene.py` | modified | yes |
| `Visualization/mixup_visuals/narration.py` | modified | not recorded |
| `Visualization/mixup_visuals/voiceover.py` | modified | not recorded |
| `Visualization/mixup_visuals/word_alignment.py` | modified | not recorded |
| `Visualization/render.py` | modified | not recorded |
| `Visualization/scene01_erm.py` | modified | yes |
| `Visualization/scene02_erm_limits.py` | modified | yes |
| `Visualization/scene03_augmentation.py` | modified | yes |
| `Visualization/scene04_mixup_intro.py` | modified | yes |
| `Visualization/scene05_input_interpolation.py` | modified | yes |
| `Visualization/scene06_label_interpolation.py` | modified | yes |
| `Visualization/scene07_regularization.py` | modified | yes |
| `Visualization/scene08_prediction_behavior.py` | modified | yes |
| `Visualization/scene09_generalization.py` | modified | yes |
| `Visualization/scripts/Mixup_Scene_Specification.md` | deleted | not recorded |
| `Visualization/scripts/Scripts.md` | deleted | not recorded |
| `Visualization/scripts/scene01_captions.json` | deleted | not recorded |
| `Visualization/tests/test_augmentation.py` | modified | yes |
| `Visualization/tests/test_erm_limits.py` | modified | not recorded |
| `Visualization/tests/test_generalization.py` | modified | not recorded |
| `Visualization/tests/test_input_interpolation.py` | modified | yes |
| `Visualization/tests/test_label_interpolation.py` | modified | not recorded |
| `Visualization/tests/test_mixup_intro.py` | modified | yes |
| `Visualization/tests/test_narrated_scene.py` | modified | yes |
| `Visualization/tests/test_narration.py` | modified | yes |
| `Visualization/tests/test_prediction_behavior.py` | modified | not recorded |
| `Visualization/tests/test_progressive_captions.py` | modified | not recorded |
| `Visualization/tests/test_regularization.py` | modified | not recorded |
| `Visualization/tests/test_voiceover.py` | modified | not recorded |
| `Visualization/tools/prepare_captions.py` | modified | not recorded |
| `Visualization/tools/prepare_voiceover.py` | modified | not recorded |
| `Visualization/voiceover.json` | modified | not recorded |
| `Visualization/mixup_visuals/english_sync.py` | new | not recorded |
| `Visualization/mixup_visuals/evidence_visuals.py` | new | not recorded |
| `Visualization/scene10_experiments.py` | new | not recorded |
| `Visualization/scene11_evidence.py` | new | not recorded |
| `Visualization/scene12_conclusion.py` | new | not recorded |
| `Visualization/scripts/Mixup_Scene_Specification_EN.md` | new | yes |
| `Visualization/scripts/english_sync_01_05.json` | new | not recorded |
| `Visualization/scripts/english_sync_06_12.json` | new | not recorded |
| `Visualization/scripts/english_timeline.json` | new | not recorded |
| `Visualization/tests/english_scene_fixture.py` | new | not recorded |
| `Visualization/tests/test_combine_preview.py` | new | not recorded |
| `Visualization/tests/test_english_scenes_06_12.py` | new | not recorded |
| `Visualization/tests/test_english_sync.py` | new | not recorded |
| `Visualization/tests/test_english_voiceover.py` | new | not recorded |
| `Visualization/tests/test_rate_survey.py` | new | not recorded |
| `Visualization/tests/test_scene04_timing.py` | new | yes |
| `Visualization/tests/test_scene05_timing.py` | new | yes |
| `Visualization/tests/test_scene06_extension.py` | new | not recorded |
| `Visualization/tests/test_video_timeline.py` | new | not recorded |
| `Visualization/tests/test_voiceover_append.py` | new | not recorded |
| `Visualization/tools/append_voiceover.py` | new | not recorded |
| `Visualization/tools/check_english.py` | new | not recorded |
| `Visualization/tools/check_english_timeline.py` | new | not recorded |
| `Visualization/tools/combine_preview.py` | new | not recorded |
| `Visualization/tools/diagnose_english_tts.py` | new | not recorded |
| `Visualization/tools/review_english_audio.py` | new | not recorded |
| `Visualization/tools/survey_english_rates.py` | new | not recorded |

Reused/shared modules and functions:

- SceneNarration/load_narrations
- VoiceoverSettings/ensure_voiceover/cache_key
- word_alignment source mapping and checksum validation
- split_caption_cues
- NarratedScene audio/captions/phrase_time/play_speech
- english_sync shared beat helpers
- existing visual components, image resources, graphs and formula constructors
- render.py shared workflow

Replaced policies:

- Narration and subtitles use the exact official English Narration.
- Old ban on TTS/audio regeneration superseded by authorized English edge-tts generation.
- Video allocations follow the consecutive 00–12 timeline; Scene06 includes its new ending.
- Whole-scene animation stretching replaced by actual phrase anchors and concurrent effects.
- Per-scene speech rates and post-production retiming prohibited; common config owns voice/rate/pitch/volume.
- Render requires valid signed cache; metadata repair is an explicit preparation action.

Speech-only pronunciation normalization preserves the original narration/subtitle tokens:

`ERM` → `E R M`, `RGB` → `R G B`, `CIFAR-10` → `see far ten`, `CIFAR-100` → `see far one hundred`, `PreAct` → `Pre Act`, `ResNet-18` → `Rez Net eighteen`, `WideResNet` → `Wide Rez Net`, `DenseNet` → `Dense Net`, `L1` → `L one`, `L2` → `L two`.

Generated artifacts:

- `Visualization/assets/voiceover_en/ (English audio, alignment, subtitles, survey and service diagnostics)`
- `Visualization/media/english/ (final audiovisual previews and measured render metadata)`
- `Visualization/media/english_preflight/ (separate silent motion review artifacts)`
- `Visualization/reports/English_Migration_Report.md`
- `Visualization/reports/English_Migration_Report.json`
- `Visualization/reports/english_quality.json`
- `Visualization/reports/timeline_check.json`

## Validation and limits

- Latest recorded test log `media\english\pytest-final-guard.log` (2026-12-07T09:06:21.510062+00:00): 22 passed, 1 warning in 3.08s
- Earlier historical test log `media\english\pytest-final.log` (2026-12-07T08:57:33.682905+00:00): 254 passed, 96 warnings in 98.42s (0:01:38)

Required remaining work and review limits:

- Combined preview does not satisfy the active scene sequence and timeline budget
- Combined subtitles do not reproduce the active official narrations in order
- Metadata validation does not establish natural prosody or pronunciation.
- Visual review is limited to the frames explicitly recorded; complete playback/listening remains separate.
- Offline ASR checks of names and numbers are diagnostic and do not replace listening.

Recorded TTS/network failures (historical attempts, possibly superseded by later successful cache):

| Scene | Rate | Attempt | Error |
|---|---|---:|---|
| 6 | +5% |  | ConnectionClosedBeforeAudio: The service closed the connection before sending any audio (close code 1006, received: turn.start, response). This is usually a temporary problem with the voice on the service side, or rate limiting or blocking of your IP address; try again later, or use a different voice or network. See https://github.com/rany2/edge-tts/blob/master/TROUBLESHOOTING.md |
| 10 | +0% | 1 | ConnectionClosedBeforeAudio: The service closed the connection before sending any audio (close code 1006, received: turn.start, response). This is usually a temporary problem with the voice on the service side, or rate limiting or blocking of your IP address; try again later, or use a different voice or network. See https://github.com/rany2/edge-tts/blob/master/TROUBLESHOOTING.md |
| 6 | +10% | 1 | ConnectionClosedBeforeAudio: The service closed the connection before sending any audio (close code 1006, received: turn.start, response). This is usually a temporary problem with the voice on the service side, or rate limiting or blocking of your IP address; try again later, or use a different voice or network. See https://github.com/rany2/edge-tts/blob/master/TROUBLESHOOTING.md |
| 6 | +10% | 2 | ConnectionClosedBeforeAudio: The service closed the connection before sending any audio (close code 1006, received: turn.start, response). This is usually a temporary problem with the voice on the service side, or rate limiting or blocking of your IP address; try again later, or use a different voice or network. See https://github.com/rany2/edge-tts/blob/master/TROUBLESHOOTING.md |

Additional service diagnostics: `assets/voiceover_en/diagnostics/service_access.json`, embedded in the JSON report.

## Commands

```powershell
# Survey representatives at all five candidate rates; valid cache is reused:
.\.venv\Scripts\python.exe Visualization\tools\survey_english_rates.py
# After recording the selected common rate in voiceover.json:
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py
# Explicit metadata repair from existing audio/boundaries, without TTS:
.\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py --force
# Execute real English schedules before preview encoding:
.\.venv\Scripts\python.exe Visualization\tools\check_english_timeline.py
# Final English audiovisual previews:
.\.venv\Scripts\python.exe Visualization\render.py --all --quality preview
# Separate silent motion preflight when audio is unavailable:
.\.venv\Scripts\python.exe Visualization\render.py --all --quality preview --silent-preflight
.\.venv\Scripts\python.exe Visualization\tools\check_english.py --require-complete
.\.venv\Scripts\python.exe Visualization\tools\combine_preview.py
.\.venv\Scripts\python.exe -m pytest Visualization\tests -q
# After preview approval only:
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production
```
