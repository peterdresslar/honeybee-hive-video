# Methods decisions

This file records consequential analysis choices used by the video pipeline. Each entry is intended to make the implemented rule, its evidence, and its revision triggers auditable.

## HV-P001: Packaged download and resequencing tools

Status: adopted for issue #6 implementation, 2026-09-06.

Decision: `hive_video.download` and `hive_video.resequence` hold the reusable implementations alongside `hive_video.fragment`. The command groups are `fragment`, `download`, and `resequence`; cluster callers invoke the installed modules directly. The unreleased interface has no legacy forwarding scripts or compatibility aliases. Resequencing exposes its existing stages individually; source-cut inspection, automatic join QC, and hash-bound manual approval remain explicit steps. The grouped `resequence render` command applies the existing QC and approval checks before calling the renderer, binding its source and complete order to the report; lower-level renderer callers retain responsibility for those checks. Installation supplies library and command-line access without bundling internal analysis, experimental recipes, or scheduler infrastructure. Resequencing dependencies are an optional installation extra.

Rationale and evidence: the downloader's archive selection/TLS path and the resequencer's deterministic helpers have focused tests, and isolated package installations reproduce tiny local artifacts. The Slurm workers hash the package implementation files in their restart signatures, including the detector used by join QC. Equivalence checks compare the same tiny inputs and existing test expectations before and after relocation; operational code locations and resulting signatures may change, while scientific parameters and output schemas remain fixed.

Alternatives and sensitivity: compatibility forwarders and alternate command spellings are unnecessary before the first public API or release. Copying a second implementation would allow methods to diverge; an unattended combined resequencing command would conceal required review boundaries. Code relocation deliberately changes current restart signatures; prior artifacts and launched plans remain associated with their recorded revisions. No jobs, transfers, or new experiments are authorized by package installation.

Affected scope: future calls through this package revision and its cluster workers. Existing method decisions HV-R001 through HV-R004 remain in force. Revisit the stage interface only with explicit evidence that review and provenance requirements remain enforceable; define compatibility requirements when a public interface is released.

API archive defaults, 2026-09-06: at the user's request, `resolve_video` defaults to the CLI's Edmond server and dataset DOI, and `download_video` defaults to the same server. Explicit overrides remain available; an alternate server must be passed to both calls. Recording selection, cache and output paths, and transfer settings remain explicit. This makes ordinary API examples use the package's established archive without repeating its address; existing calls and scheduled workers supplying those settings retain their behavior. Revisit these defaults if the package's source archive changes.

Direct download API, 2026-09-06: the user's requested `download_video(day=22, side=0, panel="top", target=...)` supersedes the preceding requirement for explicit cache paths and transfer settings. `day` selects the archive's sequential `start<N>` identifier; it does not denote elapsed days or establish calendar chronology. The filename timestamp remains authoritative. Selection and destination remain explicit; manifest caching defaults to the user cache directory, keyed by server and DOI. Transfer defaults match the CLI: a 120-second timeout, eight attempts, progress reports every 60 seconds when a callback is supplied, MD5 verification enabled, and forced downloading disabled. A previously resolved `RemoteFile` remains accepted for inspecting the published identity and size before transfer; combining it with direct selection or resolution-only overrides is rejected. This keeps the existing transfer and checksum procedure while removing an unnecessary resolution step from ordinary calls. Existing runs and scheduled worker settings are unaffected. Revisit the `day` terminology if a calendar-date selector is introduced.

## HV-P003: Local automatic resequencing with one join-review boundary

Status: adopted for the requested notebook simplification, 2026-09-09. Supersedes HV-P001's exclusion of a combined interface; existing stages and launched Slurm plans retain their behavior.

Decision: expose `run_resequence` / `hive-video resequence run` with an explicitly selected, versioned `edmond-2019-v1` profile. It follows the unattended path in HV-R002: detect, summarize, use the unchanged proposed cuts, build segments, order, and run HV-R001 join QC. An `auto_pass` proceeds through the existing guarded renderer. A `manual_review_required` outcome writes the complete flagged-join roll and stops without a final video. After watching every flagged join, one explicit `approve_resequence` / `resequence finish` call records the reviewer's identity and note with the existing artifact-bound approval, then applies the guarded renderer. Unacceptable joins still require correction through the staged tools.

The profile retains the Slurm detector cap of 400 candidates, width 128 and robust cutoff 12; adjacent candidates are grouped with gap 1 and only single-jump events are proposed. Ordering uses 10-frame trajectories at width 96 with top-k 10. QC retains maximum robust z 15 and minimum runner-up margin 2. Review clips show two seconds per side at width 824 with green join markers; the final viewing render uses width 824 and source-frame captions, followed by the pilot's `low` H.264 sharing derivative (CRF 28, medium preset, one encoder thread) for notebook playback. This profile requires 25 fps input. Source frame counts are explicitly decoded for segment construction. All stage arguments are recorded in the local run manifest. The renderer's existing nominal terminal-frame omission remains unchanged.

Rationale and evidence: the scheduler supplies orchestration, not a different reconstruction algorithm. Moving that orchestration into the package makes the notebook short while retaining inspectable intermediate artifacts and the existing gate. Source cuts remain labeled `unreviewed_pilot`, including after join approval; join QC cannot detect a missed cut inside a segment or prove absolute chronology. The bundled raw example previously produced a flagged join with robust z about 54.45, so an unattended invocation must stop for review on that input rather than relax thresholds.

Alternatives and sensitivity: retaining the full staged notebook requires users to manage implementation details; automatic approval would erase the review boundary. Fresh output directories, bound QC artifacts, recorded package/source identity, and explicit approval preserve that boundary. Failures remain failures; no automatic retry, overwrite, upload, or scheduling is added. Local results are viewing derivatives with local provenance, not newly validated inventory. Revisit the profile when source-cut or join-QC methods change, or labeled failures justify recalibration. Validate this wrapper against the existing stages on a deterministic passing fixture and the supplied flagged sample before using it in the notebook.

## HV-P002: Managed FFmpeg executables

Status: adopted for the unreleased package, 2026-09-06.

Decision: install `portable-ffmpeg==0.3.0` and `filelock` as core Python dependencies to provision both FFmpeg and ffprobe. An explicit pair of absolute `HIVE_VIDEO_FFMPEG` and `HIVE_VIDEO_FFPROBE` paths takes precedence; otherwise use a complete pair on `PATH`, or download and cache the provider's platform-specific version-8 pair on first media use. `hive-video setup-ffmpeg` prepares the pair before offline use and reports executable paths, actual versions, and SHA256 checksums. Help and archive downloading do not provision video executables. A process lock serializes provisioning and fails after 60 seconds of contention; it never breaks another process's lock. Failed selection, download, or execution remains a failure; an invalid explicit pair never falls back to another build.

Rationale and evidence: Python wrappers do not necessarily supply either executable. A candidate wheel labeled macOS universal2 contained only Intel executables. Another provider, `static-ffmpeg==3.0`, supplied native Apple Silicon binaries reporting 7.0 despite its 8.0 description; the unchanged fragment command produced only 24 decodable frames for a requested 25, independently confirmed with both managed and system decoders. It was rejected. The selected provider's native Apple Silicon 8.0 pair passes the 23 existing deterministic fragment tests and produces the requested 25 frames from the repository seed. Frame selection, encoding parameters, and validation were unchanged for that comparison.

The selected provider offers macOS and Linux ARM64/x86-64 and Windows x86-64 downloads. Its cache belongs to the installed environment. Provision it before parallel or scheduled work; Sol workers continue to select their existing module and pass its resolved executable paths explicitly, so a compute task does not download tools. Unsupported native architectures fail without substitution. Windows and Linux support here reflects provider configuration, not execution testing on those operating systems.

Alternatives and sensitivity: requiring a system package manager adds a separate installation task; maintaining platform wheels here adds a binary distribution workflow. The version-8 selector uses 8.0 on macOS and a rolling 8.1 release asset on Windows/Linux. The Python dependency pin does not freeze downloaded bytes; the provider does not verify upstream archive checksums. Setup records the actual executable identity after download, and fragment sidecars retain the actual versions and commands. Existing scientific runs remain bound to their recorded environments and revisions; exact reproduction requires those builds. Provisioning changes do not alter QC thresholds or establish equivalence of arbitrary binary versions.

Affected scope: future package installations and executable resolution in fragment and resequencing calls. Review binary provenance, platform support, and redistribution obligations as part of the separately authorized release work. Revisit if provider availability, cache handling, codec support, or an offline distribution requirement changes.

## HV-F001: Portable video fragment extraction

Status: adopted for issue #5 implementation, 2026-09-06.

Decision: the public `hive_video` fragment API takes explicit local source and output paths. Frame indices are zero-based and intervals exclude their stop index. Seconds use the nominal source frame clock: select indices from `ceil(start * fps)` through `ceil((start + duration) * fps)`, excluding the latter. A zero or omitted duration selects one PNG at `ceil(start * fps)`. Reject positive intervals containing no frames, incomplete intervals, and invalid rates; never clamp or substitute 25 fps. Inputs must report equal positive nominal and average frame rates. This metadata screen does not independently establish constant presentation timestamps; seconds denote the nominal frame clock, not absolute recording time.

Rationale and evidence: the repository seed and local resequenced Start 04 video both report 25 fps. Existing compression and review helpers change omitted-duration semantics, tolerate timing differences, or resize frames. A direct sequential FFmpeg frame-trim path gives an inspectable reference with exact ordinal selection. Tests will compare selected frame content and output frame counts on deterministic clips, including fractional frame rates and endpoints.

The derivative preserves stored pixel dimensions without automatic rotation. PNG uses decoded RGB; MP4 uses video stream zero, H.264 CRF 18, medium preset, yuv420p, and no audio. MP4 is a lossy viewing derivative. Existing media or sidecars are never overwritten. A JSON sidecar records source path/stat/probe, resolved interval, software identity, encoding settings, and the derivative checksum; it does not claim a whole-source content checksum. Shorthand selection requires an explicit search root and fails on multiple matching raw or resequenced copies.

Alternatives and sensitivity: timestamp seeking can be faster but requires equivalence checks before replacing the sequential reference. Rounding can change a boundary by less than one frame, and raw versus resequenced source choice changes chronology. Lossy encoding can affect pixel measurements. The full-source hash is omitted to avoid reading multi-gigabyte inputs solely for an ad hoc fragment; identified scientific runs still need their upstream immutable artifact records.

Affected scope: new fragment calls only; existing analysis, downloads, resequencing, and scheduled plans retain their methods. Revisit for variable-rate recordings, lossless analytical derivatives, measured long-video extraction costs, or a demonstrated need for audio or alternate geometry handling.

## HV-R001: Automatic QC for resequenced segment joins

**Status:** provisional production screen, 2026-07-26

**Decision.** Score each join in the proposed complete segment order before rendering captions or recompressing the video. The score compares the exact last source frame that the renderer will emit for segment A with the first source frame of segment B. It uses the same downsampled grayscale mean absolute pixel difference as `detect_video_discontinuities.py` and normalizes that distance with the Stage 1 whole-video median and scaled median absolute deviation:

$$
z_j = \frac{d_j - \operatorname{median}(d)}
{1.4826\,\operatorname{MAD}(d)}.
$$

The direct one-frame feature is deliberately distinct from the 10-frame, 96-pixel trajectory feature used to choose the greedy order. For every selected successor, the QC tool also scores every still-unused segment start that was available to the greedy algorithm at that ordering step.

A video is automatically cleared only when every selected join:

1. is the lowest-distance successor under the direct one-frame score;
2. has runner-up distance divided by selected distance at least $2.0$; and
3. has $z_j \leq 15.0$.

Any failed or unscorable join makes the video-level decision `manual_review_required`. Missing endpoint frames, an incomplete order, and a zero or invalid detector MAD must never produce an automatic pass. A manual review decision is a valid QC outcome rather than a software failure.

Before reassembly, the gate revalidates the report's source-video identity and the content hashes of the segment table, order, and detector metadata. When manual review is required, the approval records hashes of the report, flagged table, green-flash MP4, and caption manifest; changing any one makes the approval stale.

**Initial calibration evidence.** Three green-flash QC rolls were reviewed by the operator and all their transitions were judged clean:

- `start04_20190609_175013_side1_top`
- `start47_20190731_184423_side0_top`
- `start47_20190731_184423_side1_top`

Saved endpoint JPEGs first allowed an approximate retrospective check of 414 joins. Every approved successor ranked first. The smallest runner-up/approved distance ratio was $2.146$, the largest approved direct distance was $7.871$, and the smallest retained alternative distance was $13.170$. The original detector cutoff of $z=12$ would flag one approved Start 04 join, so the initial join-QC screen uses $z=15$ together with the independent rank and margin requirements.

The subsequent production raw-frame pass scored 420 joins across the same three videos: 142, 141, and 137 respectively. All 420 selected successors ranked first and all three videos received `auto_pass`. The smallest exact runner-up margin was $2.155743$, the largest selected direct distance was $8.013889$, and the largest exact robust score was $z=12.961261$. Thus the screen agrees with the human clean labels on these controls, but the controls still contain no known failed joins.

**Interpretation.** This procedure certifies that the reconstructed boundaries are visually smooth and unambiguous under the detector feature. It does not prove absolute chronology: a visually similar but chronologically wrong join can pass. Ordering remains the trajectory-based reconstruction, and auto-QC is a conservative shock/ambiguity screen over that result.

**Alternatives considered.**

- Reusing only the ordering cost was rejected because it would validate an order with the same feature that selected it.
- Reusing the detector's $z=12$ cutoff without calibration was rejected because it flags a known-clean join.
- Scoring the captioned final MP4 was rejected because changing caption text, resizing, and H.264 artifacts contaminate the boundary measurement.
- Treating the empirical score as a calibrated probability was rejected because the current labeled set contains clean videos but no naturally failed videos.

**Revisit when.** Re-estimate the thresholds at the video level after naturally failed joins have been labeled. Track both the fraction of videos sent to review and all observed false automatic passes. A higher manual-review rate is acceptable; evidence of a false automatic pass requires tightening or replacing the rule.

## HV-R002: Start 01 / Start 02 unattended pipeline pilot

**Status:** v1 failed before media transfer, 2026-07-27

**Decision.** Run one fixed end-to-end pilot on the top panel of side 0 for Start 01 and Start 02:

- `start01__20190606_190340_side0_top.mp4`, 32,148,912,998 bytes, MD5 `40f206a5c1cfb4367d0391038c4013e9`;
- `start02__20190607_184457_side0_top.mp4`, 32,129,316,234 bytes, MD5 `1f0c65e5ff5e4a4a91a3c053881e7fb7`.

This pilot intentionally lets Stage 1a consume the unchanged Stage 1 proposal without human source-cut inspection. That condition is recorded as `cut_review_status=unreviewed_pilot`; neither logs nor published metadata may describe those cuts as inspected. Because join QC cannot detect a source cut that Stage 1 missed inside a segment, an automatic pass remains a pilot result and not a human-validated inventory result.

Every Stage 1a outcome is published under the isolated prefix `resequenced/pilots/start01_start02_side0_top_v1/`. A `manual_review_required` video publishes its compact reports and flagged-join roll, then stops successfully without booking Stage 2. An `auto_pass` video continues through archival reassembly and verified upload, followed by the selected maximum-compression `low` derivative (H.264 CRF 28). Stage 2 tasks run one at a time because each requests 192 GB and performs heavy scratch I/O. Local work is likewise isolated under `artifacts/resequence_pilots/start01_start02_side0_top_v1/`; a bound root marker prevents a later generic compression or upload command from treating these unreviewed outputs as ordinary validated work.

**Interpretation.** The two-video run is an integration and yield probe, not a threshold estimate. The operator's prior expectation is that the present pipeline will clear more than half but fewer than 80 percent of the inventory without intervention; this pilot can reveal failure modes but is too small to estimate that rate.

**Revisit when.** Inspect both filed Stage 1a outcomes and every produced final video. Promote nothing from the pilot prefix into validated inventory until the source-cut limitation and any naturally flagged joins have been reviewed.

**Observed v1 outcome.** Revision `86cad78be24f81590ed47cd639c71ed76551a0f0` launched download array `59712692`. The cached manifest resolved both requested files, but the first actual media request failed TLS certificate verification because the tracked launcher did not carry the Sol CA-bundle setting used by the earlier successful downloads. The recorded `aftercorr` / `--kill-on-invalid-dep=yes` chain makes corresponding dependent tasks invalid rather than advancing them. The v1 scratch root, submission record, and empty-or-partial remote prefix remain the failed-attempt record and must not be deleted or reused.

## HV-R003: Verified archive TLS and Start 01 / Start 02 pilot v2

**Status:** tracked bounded retry prepared, not yet launched, 2026-07-27

**Decision.** Retry the unchanged Start 01 / Start 02 scientific plan as `start01_start02_side0_top_v2` from a new reviewed Git revision. The v2 parent pins Sol's readable `/etc/pki/tls/certs/ca-bundle.crt`, and the downloader builds one verified TLS context containing Python defaults, certifi roots, available system roots, and any explicitly configured CA bundle. Hostname and certificate verification remain mandatory.

Before submitting Slurm jobs, v2 refreshes the Edmond manifest and performs a one-byte ranged GET for each selected media file. Each probe must follow the same HTTPS redirect path as a download, return HTTP 206 with a `Content-Range` total equal to the manifest size, and remain HTTPS. This tests both the manifest and large-media trust paths without downloading the videos on the login node.

v2 has disjoint local and remote roots:

- `artifacts/resequence_pilots/start01_start02_side0_top_v2/`;
- `resequenced/pilots/start01_start02_side0_top_v2/`.

Only `/scratch/pdressla/honey-bee/downloads/` remains shared. A valid `.part` file may resume there because the downloader verifies the final byte count and whole-file archive MD5 before Stage 1 can consume it. The v2 submission record binds the failed v1 job, prior revision and submission-record hash, TLS trust file, and retry reason. The validated v1 marker and full submission record are copied into v2's private `pilot_run/` prefix as retained prior-attempt evidence. v2 refuses to start while any v1 job ID is still active in `squeue`. Before each allocation is added to the dependency chain, the parent validates its numeric Slurm ID and publishes the next append-only `submission.step00.tsv` through `submission.step04.tsv` snapshot under the private v2 prefix. After all four IDs are recorded, it publishes and byte-size verifies the final `pilot_run/submission.tsv`, so scheduler provenance does not live only on scratch even if a later stage fails. The download array is submitted held and released only after that durable record is verified; if filing fails, no pilot compute advances under an incompletely recorded plan.

**Alternatives considered.** Disabling certificate verification was rejected. Requeuing v1 with an ad hoc environment override was rejected because it would change a launched plan without a new attempt record. Deleting v1's submission record or reusing its artifact prefixes was rejected because it would erase the distinction between failed and corrected attempts.

**Revisit when.** Revisit the CA selection only if Sol changes its system trust path or the verified media probe fails. Revisit the scientific plan under the same conditions recorded in HV-R002 after v2 produces filed outcomes.

## HV-R004: Start 03 / Start 38 both-side unattended pilot

**Status:** tracked bounded pilot prepared, not yet launched, 2026-08-07

**Decision.** Run a four-video end-to-end pilot on both top-panel sides of Start 03 and Start 38:

- `start03__20190608_181426_side0_top.mp4`, 32,135,449,433 bytes, MD5 `90944e39f3c88989c867d8ecd3037a69`;
- `start03__20190608_181426_side1_top.mp4`, 32,148,250,648 bytes, MD5 `38920d37de18b08ddcb8dae196b800dc`;
- `start38__20190722_200917_side0_top.mp4`, 29,847,838,843 bytes, MD5 `94c5dfd1b140be69b933db3806cb8272`;
- `start38__20190722_200917_side1_top.mp4`, 29,857,909,536 bytes, MD5 `c9909adb163a6942732ad9539e0263be`.

The fixed launcher is `submit_start03_start38_both_sides_top_e2e_v1.sh`. It refreshes the archive manifest, verifies each resolved canonical key, and probes all four real media redirects with TLS verification before submitting work. The corresponding download, Stage 1, and Stage 1a array elements use `aftercorr` dependencies. The Stage 2 gate is limited to one 192 GB task at a time.

As in HV-R002, Stage 1 proposals are deliberately labeled `cut_review_status=unreviewed_pilot`. Automatic join QC cannot establish that Stage 1 found every source cut, so the provenance and limitation remain explicit in every published result. Every Stage 1a outcome is filed; flagged videos stop with a compact review bundle, while cleared videos continue to the archival render and `low` (CRF 28, maximum-compression) derivative.

Scratch, submission records, and Stage 1a evidence are isolated under `start03_start38_both_sides_top_v1`. Cleared deliverables use the ordinary inventory layout: archival bundles under `resequenced/reseq_<key>/` and share derivatives under `resequenced/compressed/reseq_<key>/low/`. Separating these storage destinations is an organization decision, not an upgrade of the `unreviewed_pilot` validation status. The shared raw-download directory remains safe because completed files are size- and MD5-verified. The held download array is released only after the incremental submission record has been published and verified under the pilot-evidence prefix.

**Revisit when.** Inspect the filed source-cut tables and any flagged join rolls before treating canonical-path results as validated inventory. Record the four-video automatic-clear rate as additional yield evidence, not as a calibrated population success estimate.

## HV-R005 — Recover missed cuts and test one complete path

Status on 2026-12-21 — experimental, explicit local profile `edmond-2019-v2`. HV-P003 and HV-R001 still govern v1, existing approvals and the scheduled pilots. No automatic migration of earlier results.

Can a boundary hidden inside a long segment explain apparently impossible joins? In Start 03 top side 1, four of seven 3,600-frame midpoints showed direct differences of 10.10–10.81, below the 11.206 detector threshold. The remaining three looked continuous. Conditional on 128 previously passed joins, the same arrangement won all three comparisons over 40,320 paths through eight blocks. This is evidence from one partial recording analysis.

Retain the v1 robust threshold and single-jump proposals. V2 decodes in source order and uses only above-threshold candidates. Where v1 would fill an empty candidate list from the strongest subthreshold differences, v2 allows an empty list for interval recovery. A zero MAD prevents calibration and stops the run. For v2 expose interior 1,800-frame boundaries within exact multiples of that length as additional candidates, measured from each segment's own start. Preserve explicit rejections. This lets the optimizer rejoin clean halves and avoids lowering the detector threshold for every frame. Document the new boundaries and retain the original proposals. Nonmultiples can still hide cuts. Require ten actual frames per piece, with no interpolation or padding.

Score all directed pairs by the mean absolute grayscale difference over all 100 pairs of the last and first ten frames at width 96. Compare with the direct one-frame and lag-ten measurements in QC. Use a free endpoint dummy in a minimum cost assignment, removing disconnected cycles by exact mixed integer optimization with subtour constraints when necessary. Require a single open path with a proven optimum within a 120-second solver budget. For numerical stability, subtract the minimum real edge cost and scale real edges by a common power of two in the integer solver. Every feasible assignment contains the same number of real edges. Report original costs and cycles and fail explicitly if optimality cannot be established. A greedy path and unconstrained assignment remain useful comparisons. A single optimal path can still have incorrect chronology.

At width 128, independently decode and test each selected last-to-first transition against all nonself starts and preceding ends, keeping the direct rank, margin 2 and robust z limit 15. Flag nonpositive rise from nominal lags 1–4 to 16–19 for inspection. Save the ten-by-ten matrix, lag-ten and direct distances, and an advisory estimate from the nearest within-window lag 1–9 minus one. Withhold the estimate for a nonpositive rise, a non-increasing step in the local calibration, an out-of-range corner or a tie. No gap estimate changes a frame or clock. The 100 pairs share observations. Quiet intervals, abrupt illumination changes and repeated scenes can defeat these tests.

Use every decoded source ordinal in v2. Start 03 raw frame 250157 was readable with FFmpeg and improved the S131 to S130 distance from 4.094 to 2.995. Require a fresh output because prior part lengths cannot validate a new order. Rendering must fail on missing frames or invalid coverage. Retain the historical endpoint cap only under v1. Before promotion, check the complete Start 03 order and both camera maps, replay the earlier clean controls and inspect disagreements and synthetic gaps. Revisit the cadence, scores and review thresholds on other recordings before interpreting gaps as timing measurements.

Local check on 2026-12-21 — Using only the saved Start 03 side 1 windows, we released the seven internal boundaries, three flagged joins and two nearby passed joins, keeping 126 unobserved joins fixed. With 13 blocks, ordering at width 128 and an approximate width 96 resampled from 128 agreed. The three continuous midpoints rejoined and the other four separated. All twelve joins passed against the local alternatives. The result is conditional on the fixed blocks. In 28 short windows with simulated omissions the guarded estimator recognized all 28 one-frame omissions. It withheld 20 of 28 zero-gap estimates whose corners fell below calibration. Treat a missing estimate as unknown.

## HV-R006 — Check the order against the bee tracking and number frames with its clock

Status on 2026-12-24 — provisional. Requested by the project owner. It applies only to `edmond-2019-v2` runs that are given tracking, and to the separate clock stage. Without tracking, HV-R005 is unchanged.

Join scores show that neighbouring pieces fit together. They cannot show that a whole recording is in order, and the images carry no time. The published 2019 tracking (Zenodo record 7298798) has the position of every tagged bee, three times per second, counted from local midnight. It was made without our order. Does each piece show the tagged bees where the tracking has them, and at what time was each image taken?

The clock stage finds the tags, white discs with a dark rim, in six consecutive images out of every 250. For each window it tries the clock frames from 450 before to 120 after the rate of three images per second, and keeps the one that puts moving bees closest to tags. The windows are then explained by one formula, clock frame = floor(c + rate × n) for image n in playback order. The rate is the same for the whole recording. A change of c must agree with at least four windows. About twenty images that share a clock frame with the one before, and every change of c, are then checked image by image, which fixes the formula to about 2 ms.

An order is confirmed when the tracking puts every piece where the order has it, no change of c is negative, the two windows at either end of the recording do not agree on another offset, and at least eight shared clock frames were seen where the formula puts them. A piece is a run that is continuous in the raw file, cut every 1,800 images. Each piece is searched for anywhere in the tracked days, in steps of three clock frames and without using the order, and its best match must lie within three clock frames of the formula. At most one of its counted windows may be more than one clock frame from the formula. A window is counted when its best match rests on at least 40 sightings of moving bees over its six images and is more than 2 px closer, on average, than any match three or more clock frames away. An order that is not confirmed gets no clock, and stops an automatic run. `pieces.csv` gives the best match of each piece, which shows where a misplaced piece belongs. A confirmed clock does not replace the review of joins that HV-R001 flags.

Where c rises, the camera skipped images, and their number is the rise divided by the rate. The render adds one black frame for each, marked `blank` in the frame map, so that a tracking overlay stays on the bees. Only the tracking can add frames. The gap estimates of HV-R005 still never do. Black frames alone do not make the frame number a clock. Start 04 has an image every 332.9975 ms, so counting thirds of a second runs 88 s fast by the end. Use `tracking_day`, `tracking_frame` or `clock_time` from the map.

The two cameras of a recording take turns, about 0.16 s apart, so one can stop an image before the other. When both sides have a confirmed clock, the render of the shorter side ends with black frames, captioned `recording ended` and marked `blank`, until both have the same number of frames. They continue the formula of that side. The pair is refused unless frame numbers show the same moment on both sides, to within one image, at the start and at the end. Requested by the project owner on 2026-12-31.

Until 2026-12-31 every window counted, and each piece needed one within a clock frame of the formula and at most one that was not. That refused both sides of Start 00 and Start 01, between 1 and 56 pieces each, although the search put every piece in place and no join was flagged. Their windows disagreed at night, when few bees move. A window without enough moving bees matches at random and says nothing about the order. The limit of 40 was chosen after seeing those windows, so they are not independent evidence for it. Of 2,894 windows with at least 40 sightings in these four recordings, one disagreed with the formula, and its best match was 0.07 px better than the next. Requested by the project owner on 2027-01-01.

On 2027-01-01 the present rule confirmed every piece of both top cameras of Start 00 to Start 04, and no counted window disagreed with the formula. Between 526 and 1,171 windows counted in each. Four orders damaged on purpose at night were refused: two swaps of neighbouring pieces, one of them in the quietest stretch of Start 01 side 1, a swap of two distant pieces, and a block of four pieces moved by 20 places. Exactly the misplaced pieces were named, each with its distance from its true place.

Evidence. Start 03, both top cameras, with the v2 order on 2026-12-31: all 139 pieces of each side are confirmed, by tracking alone too, and neither side has a pause. Side 0 has 250,159 images and side 1 has 250,158. Side 1 runs 0.160 s behind side 0 from start to end, and the recording stopped after the last image of side 0 and before the next of side 1. Start 04: on both top cameras all 147 pieces of the v1 order are confirmed, and the search by tracking alone puts all 147 in the same places. On each side 1,169 of 1,171 windows match the formula exactly and the other two within one clock frame. The rate is 0.99899262, so one image in 992.67 ± 0.01 shares its clock frame with the one before, 265 times in 24.4 hours. Both cameras paused at 22:29:57 on 9 June. Side 0 lost two images and side 1 lost one, and the tracking is empty there. With black frames both sides have 263,476. In a trial with the script this stage was made from, two images removed from side 0 on purpose were found exactly where they were missing. The v1 map of side 1 leaves out the last raw frame, 263474, and the clock stage puts it back at image 59,399. Tests on a made-up hive find two swapped pieces and refuse the order.

Limits. A pause of more than 40 s early in the recording leaves the search range and the order unconfirmed. A pause in the first or last 80 s or so can go unnoticed, because only one window lies beyond it. A pause or a shared clock frame can be placed an image or two early or late. At night fewer windows have a clear match, so the place of a pause is less certain there. The daylight windows after it still show how many images were lost. Tags can be found only in the original files, and only the top cameras have been lined up with the tracking.

Alternatives. Three images per second drifts by 88 s. Repeating the last image would hide a gap from anyone who trains on the video or measures motion in it. Leaving a gap out puts every later overlay one or more frames off.

Existing renders and maps stay as they are until rendered again. Revisit the limits above after the first recordings other than Start 03 and 04, and whenever an order that looks right is not confirmed.
