# Changelog

All notable changes to EEG-Dash will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- EEGDash calls MNE, MNE-BIDS, braindecode, SciPy, scikit-learn and the standard library where they now do what EEGDash did by hand, and drops code nothing used: the library is about 10% smaller (29,730 → 26,699 lines) and the ingestion scripts about 5% (22,043 → 20,766). Every BIDS repair and reader fix is kept, as are the docs site and SEO tooling. Behaviour changes: `FeaturesConcatDataset` is built on braindecode's `BaseConcatDataset` (`split` on a column with a missing value raises; `save` writes braindecode's description format; earlier saves still load); the EEGLAB `.fdt` fallback that interleaved channels and samples is removed (such a file raises `DataIntegrityError`); the download progress bar is tqdm's; `PyGithub` leaves the `digestion` extra (nothing imports it).
- Requires `mne>=1.14` (was 1.13.2); until 1.14.0 and MNE-BIDS 0.22 are on PyPI, both install from a pinned commit of their GitHub `main`. NWB recordings are read by MNE's `read_raw_nwb` (mne-python#14526); `eegdash.io.nwb` keeps one fix, for timestamps that jitter around a nominal rate (nm000371: MNE refuses them as nonuniform; the median rate is taken when it agrees with the mean rate and no timestamp strays more than 32 samples from that clock). MNE's reader also applies `channel_conversion`, a voltage `offset`, the measurement date and subject, and turns NWB interval tables into annotations (`invalid_times` becomes `BAD_nwb_invalid`). MNE 1.14 reads single-chromophore SNIRF (#14562) and processed SNIRF without probe wavelengths (#14608), so those two `eegdash.io.snirf` patches are removed; their tests remain as regression tests. The `vendored` reader status is gone. Tests and docs use `colin27_1005`/`colin27_1020`, the names of `standard_1005`/`standard_1020` since MNE 1.13 (the old names are removed in 1.14).
- A FIF recording whose next split is not on disk downloads the continuation before reading (`read_raw_bids` is called with `on_split_missing="raise"`); when it cannot be downloaded, the splits present are read with their sidecars, as before.
- The corpus pages describe `eegdash-corpus-reve-v0` in place of `eegdash-corpus-v0`: five pages (Overview, Introduction, reve-v0 Corpus (Public), reve-full-v0 Corpus (Public + Private), Pretraining REVE), every download through EEGDash (`download_zarr`, no account), the load example's normalisation in its guarded form, a PyTorch `Dataset` example, and the route by which a holder adds the 11 datasets that may not be redistributed; `corpus/v0.html` redirects to `corpus/reve_v0.html`. The packaged `eegdash-corpus-reve-v0` table gains `zarr_GB` (the bytes of each dataset's files in the store) and one converted status.
- The default cache directory is no longer the working directory: after `EEGDASH_CACHE_DIR` and an existing `./.eegdash_cache` (kept, so nothing is downloaded again), it is `$SCRATCH/eegdash` when `$SCRATCH` is writable, then `MNE_DATA`, then the platform user cache (`platformdirs`); `./.eegdash_cache` is the last resort. The resolved path is logged once (#400, #435 by Christopher Pruijsen).
- Requires `mne_bids>=0.21` (was `>=0.20,<0.21`, the cap of #552). MNE-BIDS 0.21 does five things `eegdash.io.bids` patched into 0.20, so those patches are removed: an events.tsv column named after a reserved `mne.Annotations` key is kept as `events_<name>`, a negative `duration` becomes 0, a participants.tsv `age` that is a year leaves the birthday unset, a TSV is checked whole and read as cp1252 when it is not UTF-8, and channels.tsv `NIRSCWHBO`, `NIRSCWHBR` and `NIRSCWOPTICALDENSITY` map to `hbo`, `hbr` and `fnirs_od`. `find_matching_paths` now returns `.mefd` folders, so local discovery no longer globs them itself (they would be listed twice). Two EEGDash log lines go with the patches (a negative duration set to 0, an age that is not in years): MNE-BIDS 0.21 warns for the first only at default verbosity and silently for the second; the values are the same. The epoched-container fix keeps refusing only `.set`, as on 0.20 (0.21 also lists `.fif` as an epochs container). The wrapper of the private `_find_matching_sidecar` passes 0.21's keyword-only `inherit` and `candidates` through. The epoched-container, MEF lead-sample and electrodes-space fixes stay; EEGDash's own TSV reads detect the encoding with MNE-BIDS's `_detect_file_encoding` (the `tsv_encoding` wrapper is removed). The tests of the removed patches remain as regression tests.
- Requires `mne>=1.13` (was 1.11; `mne_bids` was raised to 0.20, then 0.21: above). MNE 1.11 has no `read_raw_mef`, so MNE-BIDS left `.mefd` out of its readers and EEGDash silently dropped the 640 MEF3 records; 1.13 also reuses the MEF session across reads (mne-python#14254).
- Corpus shard planning and conversion are back in EEGDash (`eegdash.corpus_shards`, `eegdash.corpus_convert`, from the slimmed converter of eegdash-corpus #1): EEGDash does the whole multi-dataset path, download → sharding → conversion → merge (`eegdash.corpus_merge.merge_parts()`), and braindecode takes over from the store. [eegdash-corpus](https://github.com/eegdash/eegdash-corpus) remains the public paper code and now calls EEGDash.
- Corpus conversion: what #534 did, kept: `shards` packs subjects by raw bytes (20 GiB a shard, `--max-gb`; the hour and recording limits stay parameters of `EEGDashCorpus.shards`, off by default); `convert` honours `--shard`/`--n-shards`, takes `--positions` (default braindecode's bank), refuses a dataset whose raw files are not all verified, or a catalogue dataset with no manifest, unless `--accept-unverified`, reports a failing shard (its error cut at 300 characters) and a corpus dataset missing from the plan as `PROBLEM` lines and goes on (exit 1 at the end), and writes into each part the `recipe.json` bytes of #534's parts; `python -m eegdash.corpus merge --out PARTS --name N --dest D` (`EEGDashCorpus.merge`) merges in corpus order then shard number, `merge_parts(licences=)` sets each bucket's `licence` and the root's `licences` from the corpus table, and the merge is refused while a planned part is unfinished. What differs from #534, kept from #536-#538: the plan is `<out>/plan/shards.tsv`, written by `shards`; parts are `<out>/<shard>` (were `<out>/parts/<shard>`); the store is `<dest>/<name>/<name>.zarr` (was `<dest>/<name>.zarr`); the recipe is JSON, parts record the electrode-bank fingerprint, and a recording of 2,000 samples or fewer is skipped. Also different from #534: the opt-in is `--accept-unverified` (was `--unverified`); a rerun over the finished parts of a dataset that is not verified, or has no manifest, is refused without it (#534 reported them done); a shard that cannot write any session leaves no finished part, stays a `PROBLEM` and blocks the merge, which names it: remove its row from `shards.tsv`, and if it was its dataset's only shard leave the dataset out of the corpus (#534 wrote an empty finished part, reported it, and merged past it). New: an accepted part records its shard's unverified files and the dataset-level ones (all its recordings when there is no manifest) in its `summary.json` and store; the merged store does not carry them, as with #534; the merge is also refused when a corpus dataset is missing from the plan.
- Requires `braindecode[hub]>=2.1.0` and `mne>=1.13.2` (were 1.8.0 / 1.13.0). The corpus conversion and the Braindecode export were validated on braindecode 2.1.0 (its `RevePositionBank` is the default position bank); on an older braindecode the converter asks for a `--positions` bank instead of failing obscurely.
- Corpus conversion writes a flat channel as zeros: a channel whose session SD is at most 1e-6 µV (`corpus_convert.FLAT_SD_UV`) is stored as exact zeros with mean and SD 0. A flat channel keeps a residue of SD 1e-21 to 3e-11 µV, consistent with the band-pass of a constant channel (a dead reference, for example). REVE divides by the session SD and adds 1e-10 only when some channel of the session has an SD of exactly 0, so such a residue is divided by its own SD and becomes unit-variance noise (5,526 of the 55,083 session-channels with a non-zero SD below 1e-6 µV in the census's 89-dataset store, public and gated data). 1e-6 µV lies inside the range the census found empty (1e-10 to 1e-5 µV), a decade below its upper edge, and is the default `sd_floor` of `ZarrCorpusMetadata.dataset()`. Parts written before and after differ only in those channels (residue, now zeros): `dataset()` yields the same windows at its default `sd_floor`, a merge accepts both (no attribute tells them apart), and a reader without that floor sees the residue in old parts and zeros in new ones. The recipe (`reve-v1`) and the corpus versions are unchanged.
- The corpus pages install EEGDash at `62c26f9d`, which holds `ZarrCorpusMetadata.dataset()` and its options (#555, #558), `licence_tier` (#556) and `download-zarr` (#559): the reve-v0 page reads the store with `meta.dataset()` in place of its hand-written `Dataset` and shows the download from the command line.

### Added
- Corpus recipes are chosen by `EEGDASH_CORPUS_RECIPE` (default `reve-v1`, unchanged output); two BCI recipes ship, `bci-v0` (the open release) and `bci-v0-eval` (the 9 evaluation sets, never released): 200 Hz, 0.1 Hz high-pass and no low-pass, each session's last window kept zero-padded with its valid `length`, per-session median and IQR (`robust`), the recording's events (`events`, `event_types`; for the datasets a recipe names, also from the stim channel, masked to its 16 code bits (`events_from_stim`: ds003626's BDF `Status`), with events.tsv onsets and durations that declare no unit read as milliseconds (`events_ms`: ds004196), and named by another events.tsv column (`events_column`: `instruction` for ds004447)), and MNE's `BAD_ACQ_SKIP` filler at the end of a recording cropped. Their stores are version 2; a merge refuses to mix recipes.
- Corpus recipe `unibrain-eeg-v0`, the EEG preprocessing of Meta's Universal Brain (neuralset's `eeg_200hz`): 50 and 60 Hz notches with their harmonics to 300 Hz at the native rate, 0.1-75 Hz (a low-pass at or above Nyquist dropped), MNE's default `fft` resampling to 200 Hz from 100 Hz upwards, 8-s windows (1,600 samples; a window ending exactly at the recording's end kept, as neuralset counts), recordings of 33 s or less skipped, and a recording whose high-pass FIR outlasts its longest unannotated span skipped (`fir_too_long`); median and IQR and events kept, nothing refused. New optional recipe keys `notch`, `notch_max_hz`, `min_seconds`, `skip_fir_too_long`, `inclusive_end`; without `h_freq_max_ratio` a low-pass at or above Nyquist is dropped; existing recipes are unchanged. `ZarrCorpusMetadata.dataset()` reads a store with its own window (checked against its buckets), not the process's recipe.
- `ZarrCorpusMetadata.dataset()` reads version-2 stores (the padding of a session's last window reads 0, normalised or not) and takes `scale="iqr"` (centre on the session's median, divide by its interquartile range, from `robust`); `metadata=True` adds each window's `length` (its valid samples; 2000 for every window of a version-1 store). `ZarrCorpusMetadata.trials(tmin, tmax, event_id=)` gives one trial per stored event as a `ZarrCorpusTrials` dataset, `(x, pos, y)` cut across window boundaries and normalised with its session's stats, with `y`, `n_chans`, `event_id` and `n_dropped` (trials that would leave their session); refused on a store without events.
- `eegdash.corpus_merge.write_trials(store, labels)` (`python -m eegdash.corpus trials <store.zarr> --labels MAP.csv`, run after the merge and before the store's file list) writes the labels of a BCI store into it: from a label map (`dataset, event, use, label, status, recordings, window_s, head`), each bucket of a dataset with kept rows (`use` `yes` and `status` `rule` or `fix`; `check` labels are unresolved) gets `trials`, int32 `(T, 6)`: session, event onset sample, window start and stop samples (stop excluded), class code and head code; the head and class names (sorted, every class of the rows with a window kept) and the map's SHA-256 in its attributes. A row applies to the sessions whose file contains one of its `;`-separated `recordings` (all when empty; a part ending in a letter or digit is not followed by one, so `run-03` misses `run-030`), over `window_s` `a-b` seconds from the onset; a kept row without a window makes no trial; a trial whose window leaves its session is dropped and counted; an event of a session that two rows of one head match with different labels is refused before anything is written. A rerun replaces every bucket's `trials` and changes no other file. `corpus_merge.trial_problems()` (also in `zarr_problems` and the command's `PROBLEM` lines, exit 1) names a dataset with kept rows but no trial, with kept rows without a window, a kept row (named by event, head, label and recordings) that matched no event in any bucket, and a class with no trial; a missing map column or store is one `TRIALS REFUSED` line. `ZarrCorpusMetadata.trials()` reads them: with `event_id=None` on a store with `trials`, one item per stored trial over its stored window (or `tmin` to `tmax` from its onset when both are given), `y` its class code within its head, `head` each trial's index into `heads` (the sorted `(dataset, head name)` pairs), and `metadata=True` adds `label` and `head`; every trial's metadata gains `subject`. Without `trials`, or with `event_id`, it cuts the stored events as before.
- A pre-converted Zarr store is served from its corpus record on the EEGDash server (#546). `EEGDash.list_corpora()`, `get_corpus()` and `get_corpus_bundle()`, `EEGDashCorpus.from_server()` and `bundle()` read the records. `EEGDashCorpus.zarr_file_list()` reads the record's CSV file list (the `path,size,sha256` that `write_file_list` writes, plus `bucket,dataset,licence`; every row needs a byte count and a 64-digit SHA-256) and filters it with `datasets=`, `buckets=` or `licences=`, keeping the store's root `zarr.json` and the tables beside the store, and refusing a value no file has. `download_zarr()` fetches the list from the record's `s3://` `base_url` into `<cache_dir>/<name>/` through `downloader.S3Client`: a file is published only once its size (and SHA-256, with `verify="hash"`) matches, a file already there is skipped, and every file is tried before one `OSError` names the failures, so a rerun resumes. `open_zarr()` returns `ZarrCorpusMetadata`: the store's datasets, licences, buckets and sample count. The `eegdash-corpus-reve-v0` table (78 datasets) ships, with a docs page.
- `ZarrCorpusMetadata.dataset(licences=, datasets=, sd_floor=1e-6, clip=15.0)` reads a downloaded store as a PyTorch `Dataset` (`ZarrCorpusDataset`): its windows by bucket number then row, each `(x, pos)` with `x` float32 `(C, 2000)` normalised by its session's mean and SD and clipped to `±clip` (a channel whose SD is at most `sd_floor` reads 0) and `pos` the bucket's stored electrode positions `(C, 3)`, and `n_chans`, one channel count per window, for samplers that batch by channel count. Only the root attributes are read at construction; a store of another format, version or window, an unknown dataset or licence, an empty selection and a selected bucket whose group is absent from disk are refused (rerunning `download_zarr()` completes an interrupted download and checks every file; a bucket missing only some chunk files is not detected by `dataset()`). Each window is one read through Zarr, with no batched or direct shard reads yet: not yet tuned for multi-GPU training throughput.
- `licence_tier="commercial"` (keyword-only; default `None`, every licence) on `ZarrFileList.filter()`, `fetch_zarr_file_list()`, `EEGDashCorpus.zarr_file_list()`, `download_zarr()` and `ZarrCorpusMetadata.dataset()` keeps the licences of `corpus_store.COMMERCIAL_LICENCES`, CC0-1.0, CC-BY-4.0 and CC-BY-SA-4.0, from the file list (the reader: from the store's root metadata) (#548): 76 of reve-v0's 78 datasets, 3.73 TB. It leaves out the known licences of `corpus_store.NOT_COMMERCIAL_LICENCES`: the -NC licences and, by choice for its copyleft terms, GPL-3.0. A convenience filter, not access control: the root files still name every dataset, so a store downloaded with it is read with it. Another tier value, a tier with `licences=`, a bucket licence in neither set and a tier that no bucket of the file list or store is in are refused.
- `download_zarr()` asks for the datasets' licences to be accepted: it downloads no file of the store until `accept_licences=True` is passed (it reads only the record and its file list), and otherwise raises `LicenceTermsNotAccepted` (a `RuntimeError`) whose message gives the terms of the selected files (`corpus_store.licence_terms()`: each licence with its number of datasets, the datasets with no listed licence by name, and the Creative Commons attribution, non-commercial, share-alike and no-derivatives duties and the GNU licences' terms when such a licence is present). The accepted terms are logged.
- `ZarrCorpusMetadata.dataset()` gains three keyword-only options (#541), its defaults unchanged: `buckets=` keeps these bucket numbers, combined with `licences=` and `datasets=`, and refuses a bucket the store does not hold; `normalize=False` yields the stored microvolts, neither normalised nor clipped (`sd_floor` and `clip` are then ignored); `metadata=True` makes each item `(x, pos, meta)`, `meta` a dict of the window's `dataset`, `bucket`, `session` (its index in the bucket), `row` (the window's index in the bucket) and `file` (the session's source recording, from the bucket's `sessions` attribute), which torch's default collate batches.
- `python -m eegdash.corpus download-zarr <corpus>` runs `download_zarr()` from the command line: `--dest`, `--datasets`, `--buckets` and `--licences` (comma-separated), `--licence-tier commercial`, `--n-jobs`, `--level` (its `verify`) and `--accept-licences`; without `--accept-licences` it prints the `LicenceTermsNotAccepted` terms and how to accept them, a refused subset its error, and exits 1; an empty list is refused (exit 2) (#541).
- NWB recordings (`.nwb`, 99 records) load through `eegdash.io.nwb.read_raw_nwb` (MNE's reader, see Changed). Channel names, types and bads come from the BIDS `channels.tsv`.
- `eegdash.io`: one table, `READERS`, maps each extension to its reader and tags it `mne`, `tolerant` (MNE's reader plus fixes not yet in a MNE release) or `options`. The client's extension filter (`_VALID_DATA_EXTENSIONS`) and the direct fallback (`_load_raw_direct`) both read it, so the fallback now also covers KIT, BTi, Persyst, Nihon Kohden, EGI, Curry and MEF3. `read_raw_bids` runs under `eegdash.io.tolerant()`, so BIDS reads get the same fixes.
- Tolerant SNIRF (`eegdash.io.snirf`): files without `TimeUnit`/`SubjectID` and with `LengthUnit="millimeter"`/`dataUnit="dimensionless"` (on007714, on007719), 2-D `landmarkLabels` (ds007463, ds007473), and time-domain channels retyped by MNE-BIDS (`FIFF_UNIT_UNITLESS`, Kernel Flow ds006545).
- Tolerant MNE-BIDS (`eegdash.io.bids`, under `tolerant()`): `RecordingType: "epoched"` on a continuous container (`.vhdr`, `.edf`, `.bdf`; 975 iEEG recordings on NEMAR) is read as Raw by `read_raw_bids`, with `channels.tsv` types, units and bads and the events.tsv annotations, instead of being refused; only `.set` files holding trials still go to #452's fallback. An events.tsv column named after a reserved `mne.Annotations` key (`description`, nm000536) is kept as `events_<name>` instead of raising.
- `eegdash.io.fnirs_montage.read_fnirs_montage(root, recording, ch_names)`: a recording's channel positions from its dataset's `derivatives/fnirs-montage/` tree (fsaverage MRI, mm, with the provenance tier of each montage), one row per name of `raw.ch_names`. It only reads; MNE's channel locations, from the SNIRF probe in its own frame, are left as they are.
- Tolerant EEGLAB (`eegdash.io.eeglab`): v7.3 `chanlocs` fields empty on every channel (on004166; MNE raised `IndexError` or silently dropped every channel name, depending on the hash order of the fields), and events without a `type` (on008496).
- `eegdash.to_bids` brings a dataset that is not in BIDS, one that each user obtains from its data holder under the holder's terms (a gated archive EEGDash may not redistribute), to a BIDS tree at `<cache_dir>/<name>-<version>/`, the folder `EEGDashCorpus` reads a local dataset from, so `files` and `verify` can check it. One adapter per dataset says where each source file goes and how its channels are named and typed (`ChannelTable`); the core reads every header with the reader the conversion uses, so channels.tsv lists that reader's channels in its order, links the data files (symbolic links by default, or hard links or copies), writes the sidecars atomically, leaves held-out recordings out and reports them, resumes, and spreads the work over processes and job-array tasks. The tree depends only on the source, the adapter's revision and the options. The first adapter is the TUH EEG Corpus (TUEG) 2.0.1, which users obtain from NEDC (`tueg-2.0.1`: sessions `ses-<NNN>y<YYYY>`, montage as `acq`, power line 60 Hz); its held-out table, the SHA-256 of each key, leaves out the TUAB recordings and the recordings of TUEV training subjects. Command line: `python -m eegdash.corpus bids <name>-<version> --src DIR [--dry-run]`.
- `eegdash.to_bids` adapter `icare` (`icare-2.0`): I-CARE 2.0, which users obtain from the Brain Data Science Platform (BDSP) under its data use agreement, from WFDB records to BIDS. Each segment with an EEG record is one EDF file, its EEG, ECG, REF and OTHER records merged; WFDB's 16-bit codes are kept (but for a trailing part second, dropped when no EDF data record of at most 10 s, whose duration EDF's 8-character field holds exactly, divides the record, and reported as `TrailingSamplesDropped`) and each channel's physical range is derived from its gain and baseline (exact where EDF's 8-character fields allow), a missing sample is the linear interpolation of its channel's nearest valid samples, and channel types follow the signal group. Entities `sub-<patient>`, `task-icu`, `acq-h<hour>`, `run-<segment>`, no session; participants.tsv holds the clinical file's fields and the split. Needs `wfdb` (`pip install eegdash[icare]`).

### Fixed
- `eegdash.io.bids` reads an events.tsv column that events.json declares in `"Units": "ms"` as milliseconds (ds004444, ds004446, ds004447, ds004448: onsets; only the exact `ms`, as five deposits declare a misspelt millisecond unit while holding seconds); MNE dropped every such event as outside the recording. `events_in_ms()` reads undeclared onsets and durations as milliseconds; a declared unit wins.
- NEMAR datasets fetch the dataset-root `*_events.json` their document lists, into the served folder (`on004444/`). ds004444, ds004446 and ds004447 declare millisecond onsets only there, and `download_all` skipped the files of `nemar` documents, so the stores got no events. `EEGDashCorpus` requires the file: a transient failure withholds `COMPLETE`; a 404 on both data.nemar.org and GitHub marks it absent and prints an `ABSENT` line. Root events.tsv and channels.tsv are still not fetched.
- A local dataset (`<name>-<version>`) is read as a catalogue dataset is, under `eegdash.io.tolerant()` and with `on_ch_mismatch="rename"`. A tree whose channels.tsv cleans the file's labels (`Fp1` for `EEG FP1-REF`) was refused, every recording a `load_error`; a channels.tsv with another number of rows still sets no name: the recording keeps the file's own labels, and is skipped when they do not resolve.
- fNIRS channels keep their type. MNE-BIDS 0.20 maps only `NIRSCWAMPLITUDE` (and `NIRS`) of the BIDS fNIRS types, so channels.tsv `NIRSCWHBO`, `NIRSCWHBR` and `NIRSCWOPTICALDENSITY` turned the `hbo`, `hbr` and `fnirs_od` channels of MNE's SNIRF reader into `misc` (nm000641, nm000714: 62 of the 64 NEMAR fNIRS deposits that read as all-`misc` use these types). `eegdash.io.bids` maps them under `tolerant()`; the samples are unchanged.
- Directory recordings (MEF3 `.mefd`, CTF `.ds`) download as S3 prefixes. They were fetched as one object and failed with "Primary data file not found on S3" before any reader ran.
- Concurrent downloads no longer publish each other's half-written file. `download_all` fans records out over threads, and records share destinations: every record of a dataset resolves the same root metadata, and every run of a subject the same `_electrodes.tsv` and `_coordsystem.json`. `nemar.download_one` stages every transfer at a fixed `<dest>.part`, so callers sharing a destination opened the same staging file, truncated each other's bytes, and whichever finished first renamed onto the destination whatever the staging file held at that instant — routinely nothing. The losers then failed their own rename with `FileNotFoundError`, swallowed as a warning, and the `if dest.exists()` guards latched the truncated file for every later run. On `nm000183` a clean single-subject download landed a 0-byte `participants.tsv` against the 441 bytes the manifest declares, and a full run left 5 of 14 `_electrodes.tsv` empty, which surfaces downstream as `KeyError: 'name'` from `mne_bids`. `_download_via_nemar` now stages each transfer under a name unique to the caller and publishes it with `os.replace`, so concurrent callers no longer share a staging file — across processes as well as threads, which matters because the SLURM example shares one `EEGDASH_CACHE_DIR` across 50 array tasks and a `threading.Lock` cannot span those. The per-destination lock is kept on top, where it now serves to deduplicate rather than to protect: 86 records of `nm000183` resolve one `sub-012_electrodes.tsv`, and only the first transfers it. Relatedly, `nemar.download_one` *returns* its verdict rather than raising, and discarding it published corruption as success — `commit()` reopens the staging file in append mode, which creates it, so a caller whose staging file a peer had already consumed wrote a 0-byte destination and reported OK. The result is now checked and a non-OK transfer discarded. Two writers outside this path (`S3Client.get_file`, and the inline-sidecar and GitHub-raw writes in `_resolve_one_nemar_entry`) still stage at a fixed name; that is a pre-existing defect and is left for a follow-up.
- NEMAR downloads include the `scans.tsv` of a dataset that has no session level. The sweep added in #406 built the path as `sub-X/ses-Y/sub-X_ses-Y_scans.tsv` and returned early unless the second path component started with `ses-`, so a `sub-X/<datatype>/` layout never asked for the file it keeps at `sub-X/sub-X_scans.tsv` — all 14 on `nm000183` and all 24 on `nm000182`. The entities are now taken from the path components that exist.
- Digestion enumerates the BIDS JSON sidecar of every datatype. `_DEP_SUFFIXES` listed `_eeg.json` and `_nirs.json` but neither `_ieeg.json` nor `_meg.json`, so no iEEG or MEG record carried its sidecar as a dependency and clients never fetched it — none of the 632 records of `nm000183` nor the 257 of `nm000182` list one, leaving `raw.info["line_freq"]` at `None` for a dataset whose sidecar declares `PowerLineFrequency: 50`, and the downloaded tree short of a file BIDS requires. Rather than extend the hand-maintained list (which had already drifted, and still lacked `_emg.json`), the sidecar name is now derived per record from that record's own BIDS suffix, so it cannot drift again and a record no longer picks up a co-recorded datatype's sidecar from a shared session directory. `dep_keys` is written at digest time, so already-digested datasets need a re-ingestion to pick the above up — and it must be `5_inject.py --force`. `ingestion_fingerprint` is computed from file paths and sizes only, so a plain re-run produces an identical fingerprint, `filter_changed_datasets` skips the dataset, and the rebuilt `dep_keys` is discarded.
- Ages under one year are kept. Digestion read `participants.tsv` ages as `int(float(age))` and kept them when 0 < age < 120, so infant cohorts (many fNIRS datasets) lost every age, and ages in months or days were read as years. Ages are now kept in years with their fraction (whole years stay `int`); a unit other than years is applied only when the age column's `participants.json` entry declares exactly one unit in `Units` (free text there still reads as years), and is recorded in `demographics.participants_age_units` so the dataset page converts the per-subject ages the same way. Infant cohorts are drawn in months on the page.
- Dataset documents carry the paper that describes the dataset. The BIDS digest dropped the paper DOI the source catalogue gives, so every page lacked "Read paper" and "Paper DOI" unless its README had a paper badge. It now takes, in order: the README "Paper DOI" badge; else the deposit's `code/paper_match/match.json` record when present, and then only a paper it confirms (its `_paperenrich.confirmed_paper`, else its document when that is a paper, else a paper its evidence quotes when the document is the data record it read; the data record is never the paper, in any version); else, for OpenNeuro, the `associatedPaperDOI` its authors declared. A NEMAR dataset with neither a badge nor a confirmed record gets no paper link: NEMAR's DataCite relations are no confirmation (some name a method paper or another study). Stage 1 now records only an `IsDescribedBy`, then `IsSupplementTo`, identifier as the NEMAR paper, never a `References` one (a methods or toolbox paper). Values that are not a DOI, and the dataset's own DOI in any version, give none. The manifest-only digest (API-only sources) is unchanged.
- Dataset pages of fNIRS datasets: the per-subject demographics fallback query includes fNIRS records (suffix `fnirs`/`nirs`), and the Sidecars card lists `nirs.json` and `optodes.tsv`.
- The README year fallback no longer returns "19" or "20": its bare-year pattern captured only the century, so a README mentioning "2019" but no "(YYYY)" gave the year "20". Years inside identifiers (DOIs, URLs, `sub-2019`, version strings) are no longer taken as the dataset year, nor are numbers next to a unit (`2048 Hz`, `2000 ms`, `2000 milliseconds`, `2000 kΩ`, `1998 events`), numbers inside a number range, tolerance or dimension (`2000–4000 Hz`, `2018–2019`, `between 2015 and 2017`, `2000 ± 500 ms`, `1920 x 1080`) and years after the current one: no year is shown rather than a wrong one.

## [0.9.1] - 2026-09-10

### Changed
- Tutorials use real EEGDash recordings and EEGPrep, with small downloads for documentation CI (#411).
- Updated the 2025 and 2026 challenge tutorials, including externalizing prediction, image retrieval, sleep onset, and EMG-to-pose (#412).

### Fixed
- Embedded EEGLAB recordings no longer request unnecessary FDT companions (#415).
- Fresh loaders resume missing NEMAR companions when the primary recording is already cached (#416).
- Preserve the BIDS recording entity when loading datasets (#412).
- Link the NeuroAI interoperability tutorial to the current pretraining example (#415).
- NEMAR downloads no longer write a recording's binary payload over one of its sidecars. `_resolve_nemar_uris` returned only the dependencies that still needed fetching — entries written to disk during resolution, or skipped after a resolution failure, contribute no URI — but the caller re-paired that filtered list against the full `_dep_paths` by position, under `zip(..., strict=False)`. Every dependency after the first omission was therefore downloaded to the wrong path. BrainVision iEEG datasets are the worst case, because only the `.eeg` annex object comes back as a URI while every sidecar is fetched inline: on `nm000182` the single surviving URI paired with dependency 0, so all 257 runs took a 50 MB `.eeg` payload on top of their `*_channels.tsv` and no `.eeg` was written at all. `skip_existing` did not protect the sidecar — it treats a size mismatch against the remote object as a stale local file and unlinks it — and the post-download size check passed, because the bytes did match the object that was requested. Resolution now returns `(uri, destination)` pairs so a URI can never be separated from its destination, and the two `zip` calls that pair keys with destinations are `strict=True`

## [0.9.0] - 2026-08-31

### Changed
- Require `braindecode[hub]>=1.8.0`.

## [0.8.5] - 2026-08-31

### Added
- EEG 2026 challenge tutorial gallery, including the EMG-to-text track (#405)
- Retired OpenNeuro dataset ids keep resolving **for clients on this version or newer**. NEMAR re-hosts OpenNeuro datasets as `on<NNNNNN>`, and the prefer-NEMAR retirement deletes the `ds<NNNNNN>` twin; queries naming a `ds` id that returns nothing are now retried once against its NEMAR twin. Ids that still resolve on their own are never rewritten, and `{"$in": [...]}` lists of ids are covered too. Note this is a client-side shim: already-installed older copies of `eegdash` still see an empty result for a retired id, so a server-side alias (or a tombstone left at retirement instead of a hard delete) remains the durable fix. Query shapes other than a plain id and `$in` (regular expressions, negated lists, boolean combinators) are not aliased (#404)

### Fixed
- NEMAR downloads now include each session's BIDS ``scans.tsv`` metadata, so consumers can use recording-level metadata after download (#406)
- NEMAR mirrors of OpenNeuro datasets are downloadable again. `on<NNNNNN>` is a byte-identical re-host of `ds<NNNNNN>`, but it carried `storage.backend = "nemar"` — a deliberate *non-fetchable* marker, because NEMAR's own bucket is closed. Retiring the `ds*` twin therefore left the data unreachable for those datasets. `on*` records now resolve to OpenNeuro's public bucket under the OpenNeuro id (`on005863` -> `s3://openneuro.org/ds005863`); native `nm*` datasets keep the `nemar` marker. Existing records are healed in place by `correct_storage_inplace` on load, so no re-ingestion is required (#404)
- Injection no longer reports success while writing nothing. `request_json` applied `raise_for_status` only on its normal return path, so retries exhausted on a status condition (429/5xx) returned `(None, response)` without raising and every rejected batch was recorded as "0 written, no error". Combined with the API's `100/minute` rate limit this silently discarded whole runs — production received no new record between 2026-05-31 and 2026-08-27 while each run reported `Errors: 0` (#404)
- OpenNeuro digestion is unblocked. The `digestion` extra declared plain `httpx`, but the manifest client opens with `http2=True`, so any dataset touching it died with `ImportError: Using http2=True, but the 'h2' package is not installed`. Declaring `httpx[http2]` took a full OpenNeuro digest from 389 success / 211 errors to 597 / 3 (#404)
- A git-annex pointer `.vhdr` no longer discards an entire dataset: the MNE fallback step now degrades on any header-parse failure, per the cascade's "never raise on a single record" contract (#404)
- The digest workflow commits validated output even when some datasets fail, instead of discarding hundreds of good digests because a handful errored (#404)

### Changed
- `eegprep` is constrained to `>=0.2.23,<0.3`: 0.3.0 dropped the top-level `utils` module that braindecode 1.7.0 still calls, which broke the documentation gallery (#404)
- The daily ingestion pipeline consumes NEMAR only, and retires the OpenNeuro `ds*` twin of any dataset NEMAR re-hosts as `on*` (#404)
- The inject step streams the injector's output instead of buffering it into a shell variable, so a multi-hour run is observable while it runs (#404)

## [0.8.4] - 2026-07-01

### Fixed
- Replaced `s3fs` with `boto3` for S3 downloads, unpinning `botocore` so `eegdash` no longer conflicts with other packages' `botocore` requirements (#398)

### Changed
- Documentation site: performance overhaul (virtual-scrolled dataset table, lazy-loaded Plotly, dropped a ~1.5&nbsp;MB icon bundle, shrank two ~7&nbsp;MB API pages), `prefers-reduced-motion` accessibility support, and deployment moved to the GitHub Pages Actions flow (#394, #395, #396)
- Repository slimmed: dead history (scratch notebooks, caches, generated dumps) purged and `uv.lock` untracked, cutting a fresh clone from >200&nbsp;MB to ~17&nbsp;MB

## [0.8.3] - 2026-06-23

### Added
- `EEGDash.find` now warns when an explicitly requested filter value (e.g. a misspelled task inside a list of tasks) matches no records, instead of silently dropping it (#141)
- `EEGDashDataset` validates `target_name`: the field is auto-added to `description_fields`, and a `ValueError` (listing the available fields) is raised when the target is missing for every recording — typically a misspelled name such as `"p-factor"` for `"p_factor"` (#21)
- `EEGDashDataset` gained a `remove_nan_targets` parameter (default `False`): when `target_name` is set and `remove_nan_targets=True`, recordings whose target is missing (None/NaN) are dropped with a warning (#22)

- `build_query_from_kwargs` (and therefore `EEGDashDataset`/`EEGChallengeDataset` keyword filters) accept a compiled `re.Pattern`, translated into a MongoDB `$regex` query with `IGNORECASE`/`MULTILINE`/`DOTALL` flags mapped onto `$options` (#135)

### Fixed
- Co-installing `eegdash` alongside packages that declare an unbounded `numpy>=2.1` no longer backtracks `numba` to 0.53.1 / `llvmlite` 0.36 (which fail to build on Python ≥3.10). `numba` is now floored (`>=0.61`, and `>=0.60` on the Intel-Mac `<0.61` path), so the resolver settles on a recent `numba`/`llvmlite` and caps `numpy` to numba's supported range instead (#170)

### Documentation
- `EEGDashDataset` and `EEGChallengeDataset` docstrings now enumerate the allowed keyword filters (`ALLOWED_QUERY_FIELDS`), document scalar/list (`$in`) usage, clarify that non-filter keywords such as `target_name` are forwarded to braindecode, and note that a misspelled filter name is silently forwarded rather than raising (#211)

## [0.8.2] - 2026-05-30

### Changed
- NEMAR records no longer embed sidecar file contents in `storage.sidecar_inline`. Sidecars/companions are fetched on demand from data.nemar.org via `nemar-py` (version-pinned manifest, checksum-verified), with the GitHub-raw pointer kept as a legacy fallback. Shrinks records ~250 KB → ~1.5 KB (a 1000-record API page dropped from ~258 MB to ~1.7 MB) and avoids serving stale digest-time snapshots (#369)

### Fixed
- `EEGDashDataset.download_all()` now fetches NEMAR recordings, which were previously skipped because their `_raw_uri` is resolved lazily (#369)

## [0.8.1] - 2026-05-29

### Fixed
- Restored feature-extraction and dataset-IO work unintentionally removed by #359: feature decorators/extractors, the complexity/connectivity/signal feature banks, and `eegdash.dataset.io` (#365)

### Added
- Ingestion pipeline: golden-test safety net (InjectionPlan / ValidationReport / montage snapshots) plus a DDD-lite glossary and ADRs documenting the typed-pipeline design (#364)

## [0.8.0] - 2026-05-28

### Added
- New public APIs: `eegdash.splits` (subject-aware split utilities) and `EEGDashDataset.summary` / `preview` / `filter` / `search_datasets` for in-memory query and inspection
- 22-tutorial sphinx-gallery rewrite plus HPC how-tos and concept pages
- NEMAR `onNNNNNN` IDs (OpenNeuro mirrors on data.nemar.org) are recognised as the NEMAR backend (#361)
- `nemar-py>=0.2.0` runtime dependency: data.nemar.org access (manifest, BIDS-path → annex-key, streaming download) is delegated to the official client (#361)
- Features module additions: `spectral_peak_frequency`, more connectivity features, `preprocessor_as_feature` wrapper, channel-picking on extractors
- Documentation: per-dataset pages with embedded trace viewer + electrode explorer; SEO and performance overhaul

### Changed
- Bumped `mne-bids` minimum to `0.19.0`
- Ingestion pipeline refactor: pydantic-settings configs, shared seam modules, and new test infrastructure under `eegdash-testing-data`
- `eegdash.features.fit_feature_extractor` kept as a backward-compat alias for the new feature-extraction entrypoint

### Fixed
- Loader robustness sweep across the 522-dataset catalog: companion-file auto-discovery (`.fdt`/`.eeg`/`.vmrk`), git-annex pointer resolution, split-FIF handling, BIDS metadata recovery (encoding, decimal separator, whitespace, `acq_time` timezone), and clean `DataIntegrityError` paths
- NEMAR anonymous S3 + GitHub access works end-to-end; ingestion now reconciles `source`/`storage.base` against the dataset ID pattern, and sidecars are inlined at digest time to avoid runtime GitHub round-trips
- `_generate_coordsystem_json` recognises the `emg` BIDS datatype and writes `EMGCoordinateSystem` / `EMGCoordinateUnits` per BEP 030 (#361)
- Intel-Mac install (#294)

### Removed
- Legacy tutorial entrypoints superseded by the new gallery (`examples/tutorial_minimal.py`, `examples/tutorial_transfer_learning.py`, several `examples/noplot_tutorial_*.py`)

## [0.7.2] - 2026-04-29

### Added
- NEMAR digest-time sidecar inlining: `storage.sidecar_inline` carries small text BIDS sidecars (TSV/JSON/README) so the runtime never round-trips to GitHub for an enriched record (#334)

### Changed
- Quieted canonical-alias collision logs in the dataset registry; refreshed `uv.lock` (#333)

## [0.7.1] - 2026-04-29

### Fixed
- NEMAR anonymous S3 + GitHub access end-to-end: stop probing with `ListBucket`, use `s3fs.get_file()` for direct anonymous `GetObject`, and route via GitHub-pointer-first with the largefiles annex rule (#332)

## [0.7.0] - 2026-04-28

### Added
- Pick-channels feature for feature extractors (#302)
- Canonical-name aliases for dataset class registry (#306)
- Feature-as-preprocessor wrapper, including `preprocessor_as_feature` (#308)
- Montage registry pipeline with S3 FIF header fallback (#325)
- Embedded electrode-explorer iframe on each dataset documentation page (#326)
- Feature dataset and extractor improvements (#323)
- Feature extractor addons (#331)

### Fixed
- Reconcile `source` / `storage.base` against `dataset_id` pattern in ingest (#329)
- Feature column-naming consistency in extractor output (#330)
- `signal_decorrelation_time` logic correction (#328)
- NEMAR source detection and removal of three redirecting OpenNeuro IDs (#327)
- Dataset hero badge row alignment by pinning each `:width:` to SVG natural size (#324)
- `requestIdleCallback` signature plus shield-badge aspect ratio (#322)
- Restore `_rewrite_sitemap_index` dropped during #318 rebase (#321)
- Rewrite homepage entry to canonical bare-host URL in sitemap (#319)
- SEO batch-2: short/missing metas, duplicate tags, plus local validator and audit log (#318)
- Cap long meta descriptions broken by an apostrophe regex (#317)
- P0+P1 figure fixes — Sankey SVG export, clinical split, growth log, bubble labels

### Changed
- Refactor bivariate iterator to enforce directed/undirected logic on metrics (#309, #310)
- Convert feature class decorators to functions (#305)
- Minimize runtime dependencies; replace parquet with safetensors for feature serialization

### Performance
- Drop 2.2 MiB per-page payload, recover 1.1K+ 404s, add GSC/Bing/IndexNow hooks (#315)
- Vendor Fuse.js plus post-build asset fingerprinting (#320)

### Documentation
- Polish catalog charts, table, intro and extend author-year alias resolution (#307)
- Structured data, Open Graph cards, meta descriptions, JS gating (#311)
- Agent-readiness, library-first hero, paper-accurate citation block (#312)
- `llms.txt` coverage, `dataset_summary.md` shrink, directive hints (#314)
- Remove AI-isms across user-facing documentation (#316)
- Redesigned social card with brand identity and code snippet

## [0.6.0] - 2026-04-06

### Added
- Publication-quality chart redesign with PDF export (#299)
- EEGDash API tutorial (#283)
- Intel Mac system support with conditional `numba` and `torch` pinning (#294)
- Preprocessor output type system with documentation and inspection (#278, #289, #290, #291, #292)
- Feature extractor configuration files (#286)
- Optional recording-info parameter for feature extractors (#284, #285)
- `on_error` parameter to skip bad records during data loading (#276)
- CTF direct reader for `.ds` directories (#279)
- BrainVision handling with auto-repair and metadata generation (#236)
- Enhanced documentation search with autocomplete and live search (#238)
- fNIRS metadata extraction support (#238)
- EDF/BDF metadata extraction via MNE
- Auto-sync dataset CSV with git-annex size correction (#298)
- Duration computation for recordings
- `datasets_dict` dictionary for programmatic dataset access (#209)
- HTTP API client (#214)
- `acq-` BIDS entity support in record pipeline (#247)
- Pathology and modality labels for dataset summary (#212)
- Number of sessions column in dataset summary table
- Unified color palette across plots and CSS tags

### Fixed
- Reliable data loading across 522 EEG datasets (#282)
- Git-annex key path resolution to BIDS names for S3 downloads (#280)
- BIDS TSV whitespace-padded `n/a` values (#278)
- BIDS coordinate system validation and extended non-numeric run fallback (#277)
- EEGLAB format: truncated `.fdt` handling (#266), epoch/trial mismatch (#275), latin-1 encoding (#269), error handling (#272)
- CTF "Illegal date" handling for numeric dash dates (#262)
- Corrupt MAT/EEGLAB file detection (#265)
- Participants.tsv subject/session ID repair (#264)
- Non-numeric run entities via `check=False` in BIDSPath (#263)
- Empty or malformed `channels.tsv` handling (#270)
- Auto-discovery and download of companion files `.fdt`, `.eeg`, `.vmrk` (#268)
- Split FIF file handling and continuation file downloads (#273)
- TSV encoding fallback order (#240, #241)
- Case-insensitive BIDS sidecar matching for task entity mismatches (#242, #243)
- Duplicate `participant_id` in `participants.tsv` (#244)
- European comma decimal separators in BIDS TSV files (#257)
- iEEG `coordsystem.json` key handling (#236)
- Git-annex key pointer rewriting in VHDR files (#259, #261)
- Corrupt data, bad timestamps, and invalid BIDS entity handling (#260)
- Directory-based format recursive download support (#253)
- Dynamic `cumulative_sizes` and accurate `nchans` computation (#243)
- BIDSPath entity extraction for git-annex datasets (#245)
- Subject/participant TSV fallback handling (#248)
- Signal filter preprocessor bug (#288)
- Anonymous hyperlinks in docstrings to avoid duplicate target warnings
- MNE/Dataset compatibility with retry handlers for multiple failing datasets (#271)

### Changed
- Switched to released PyPI versions for MNE and MNE-BIDS dependencies
- Required `pandas>=2.0` (#210)
- Consolidated `_load_raw` error handling into single retry loop
- Expanded default BIDS modalities to include SNIRF
- Bumped `braindecode` dependency to `>=1.4.0`

### Documentation
- Full docstrings for Features module (#281, #287)
- Dataset documentation with tags, feedback section, and visualization updates (#235)
- P3 oddball tutorial updates (#192)
- Improved dataset page layout and README parser

## [0.5.0] - 2026-01-07

### Added
- New EEGDash logo and branding assets (#200)
- CNAME configuration for custom domain support (#187)
- Favicon configuration for documentation
- Preprocessors as standalone functions (#194)
- Data digestion pipeline v2 (#193, #215)
- Mass ingestion fixes and optimization (#227)
- HPC, Docker, and Singularity usage examples
- Age regression tutorial
- iEEG documentation

### Fixed
- Warning spam during EEGChallengeDataset download (#226)
- Sphinx documentation build warnings
- Import path resolution in documentation generation
- Completed missing entries in the dataset summary table

### Changed
- Updated repository organization to eegdash/EEGDash
- Updated license from GPL to BSD-3-Clause (#199)
- Updated color theme to match new logo (primary blue: #003D82, accent orange: #FF8000)
- Updated GitHub references to new organization
- Cleaned up legacy code and removed dead code (#182, #184)
- Use API dataset summary for CI docs (#224)

### Documentation
- Parallelized documentation build for faster generation (#232)
- Improved quickstart guide aesthetics (#232)
- Regenerated dataset summary and documentation (#220)
- Enhanced footer with logo branding
- Updated tutorial documentation (#202)
- Improved documentation styling and visual hierarchy

## [0.4.1] - 2025-10-21

### Added
- Treemap visualization for dataset statistics
- Sankey, bubble, and ridgeline plots for data exploration
- Time estimation feature for tutorials
- User guide documentation for EEGDash
- Warning system for nonexistent query conditions
- Full API documentation

### Fixed
- Python 3.10 compatibility issues with type annotations
- S3 download timeout handling for large files
- Cache directory inconsistencies in CI/CD
- MongoDB connection warnings and error messages
- Import errors in feature modules
- Documentation generation warnings
- Orphaned documentation files

### Changed
- Optimized offline mode performance (2x speedup)
- Replaced isort with ruff for import sorting
- Improved BIDS metadata caching efficiency
- Enhanced dataset loading speed
- Cleaned up legacy code and removed dead code

### Performance
- 2x speedup in offline dataset loading
- Vectorized feature extraction
- S3 download retry logic with exponential backoff

### Documentation
- Added user guide
- Improved API documentation structure
- Added tutorial time estimates
- Updated logo and visual assets
- Enhanced developer notes

## [0.4.0] - 2025-10-11

### Added
- Dataset registry system for dynamic OpenNeuro dataset registration
- Support for multiple data releases
- Mini-release functionality for testing and development
- Enhanced BIDS dataset integration
- Feature extraction preprocessing as standalone functions
- PyArrow support for saving/loading feature dataframes
- Visualization tools for dataset distribution (bubble plots, Sankey diagrams)

### Fixed
- GitHub worker configuration to reduce costs (Linux-only by default)
- Cache directory path resolution across different platforms
- Download functionality for BIDS dependencies
- Pre-commit hook configuration issues

### Changed
- Refactored `load_eeg_attrs_from_bids_file` for better modularity
- Moved feature preprocessing logic to separate functions
- Improved CI/CD caching strategy for datasets
- Updated GitHub Actions workflow for better efficiency

### Security
- Improved MongoDB connection string handling
- Enhanced environment variable management

## [0.3.x] - 2025-09-xx

### Added
- Sphinx documentation system with GitHub Pages deployment
- Custom API documentation pages
- Sex classification tutorial
- P3 oddball and audio task tutorials
- Field consistency validation tests
- Support for EEGLAB (.set) file format
- Rich console output for better user experience

### Fixed
- Downloader module isolation and error handling
- Cache directory default behavior
- Import paths for various modules
- Logo and branding assets

### Changed
- Improved documentation structure and organization
- Enhanced tutorial examples
- Better error messages and logging

### Documentation
- Initial documentation deployment to GitHub Pages
- Added end-to-end examples
- Created tutorial notebooks for common tasks

## [0.2.0] - 2025-xx-xx

### Added
- NeurIPS 2025 challenge support
- Custom S3 bucket specification capability
- Support for braindecode 1.0+
- Type hints for top-level functionality
- Field consistency testing

### Changed
- Upgraded to latest braindecode version
- Improved API consistency
- Enhanced database query capabilities

### Fixed
- Pre-commit hook configurations
- API compatibility with newer dependencies
- Various import and dependency issues

## [0.1.x] - Initial Releases

### Added
- Initial EEGDash API for MongoDB queries
- EEGDashDataset for PyTorch-compatible data loading
- EEGDashBaseDataset for single recording access
- BIDS format support
- S3 data downloading functionality
- MongoDB connection management
- Feature extraction framework with 60+ features:
  - Complexity features (entropy, Lempel-Ziv complexity)
  - Connectivity features (coherence, imaginary coherence)
  - CSP (Common Spatial Pattern) features
  - Dimensionality features (fractal dimensions, Hurst exponent)
  - Signal features (statistical measures)
  - Spectral features (power, entropy, bands)
- OpenNeuro dataset integration
- HBN (Healthy Brain Network) specific preprocessing
- Braindecode integration for preprocessing
- pytest-based testing infrastructure

### Infrastructure
- GitHub Actions CI/CD pipeline
- Pre-commit hooks with ruff linting
- Sphinx documentation setup
- PyPI package publishing automation

---

## Release Schedule

- **Patch releases** (0.x.Y): Bug fixes, documentation updates (as needed)
- **Minor releases** (0.X.0): New features, non-breaking changes (monthly to quarterly)
- **Major releases** (X.0.0): Breaking changes, major refactors (when necessary)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## Links

- **Homepage**: https://eegdash.org/
- **Repository**: https://github.com/sccn/EEG-Dash-Data
- **Documentation**: https://sccn.github.io/eegdash
- **PyPI**: https://pypi.org/project/eegdash/
- **Issues**: https://github.com/sccn/EEG-Dash-Data/issues

## Authors and Contributors

### Core Team
- **Bruno Aristimunha** (b.aristimunha@gmail.com)
- **Arnaud Delorme** (adelorme@gmail.com) - Swartz Center for Computational Neuroscience, UCSD
- **Young Truong** (dt.young112@gmail.com)
- **Aviv Dotan** (avivd220@gmail.com) - Ben-Gurion University
- **Oren Shriki** (oren70@gmail.com) - Ben-Gurion University

### Contributors
- Pierre Guetschel
- Vivian Chen
- Christian Kothe
- And many others who have contributed through pull requests and issue reports

## Acknowledgments

EEG-DaSh is a collaborative initiative between the United States and Israel, supported by the **National Science Foundation (NSF)**. The partnership brings together experts from:
- **Swartz Center for Computational Neuroscience (SCCN)** at UC San Diego
- **Ben-Gurion University (BGU)** in Israel

## License

This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.

---

## Version History Summary

| Version | Release Date | Key Features |
|---------|-------------|--------------|
| 0.7.2 | 2026-04-29 | NEMAR digest-time sidecar inlining; runtime never round-trips to GitHub for enriched records |
| 0.7.1 | 2026-04-29 | NEMAR anonymous S3 access fix (GitHub-pointer-first, anonymous GetObject) |
| 0.7.0 | 2026-04-28 | Montage registry, electrode-explorer integration, feature-as-preprocessor, parquet→safetensors, SEO/perf overhaul |
| 0.6.0 | 2026-04-06 | Reliable loading across 522 datasets, publication charts, API tutorial, fNIRS support |
| 0.5.0 | 2026-01-07 | New branding, digestion pipeline v2, preprocessors as functions, BSD-3 license |
| 0.4.1 | 2025-10-21 | Performance optimizations, visualization tools, comprehensive documentation |
| 0.4.0 | 2025-10-11 | Dataset registry, feature preprocessing refactor, multi-release support |
| 0.3.x | 2025-09-xx | Documentation system, tutorials, GitHub Pages deployment |
| 0.2.0 | 2025-xx-xx | NeurIPS challenge support, braindecode 1.0+ compatibility |
| 0.1.x | 2024-2025 | Initial release with core functionality |
