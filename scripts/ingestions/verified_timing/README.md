# Recording measurements from the December 2026 timing audit

The Stage 5 injector uses these measurements for seven studies where the
digest lacks reliable timing. They reproduce the verified metadata in the
EEGDash export ``20261224T181912Z-314985c065``. The audit used the recordings
in the dataset listings at ``8bcdcb2693a8b2722c187695ba697acdd036f76c``.

Each key is the SHA-256 of Python's UTF-8 encoded
``json.dumps([dataset, bids_relpath, storage["annex_keys"]], sort_keys=True)``.
A new path, raw file or annexed companion needs fresh verification.
Keep continuous sample counts absent for epoched recordings. A conflict
with another measurement stops the affected dataset from entering the plan.

| Dataset | Recordings | Evidence |
| --- | ---: | --- |
| on002001 | 69 | CTF SCLK01 advanced five ticks per sample at 2400 Hz. Sum the valid samples across trials, excluding trailing zero padding. Store duration only. |
| on003380 | 1 | EDF signal headers, record count and payload byte count. |
| on004127 | 73 | BrainVision sample interval, channel count and float32 payload size. |
| on004598 | 20 | EDF+ record and signal headers, excluding the annotation channel from sample counts. |
| on005028 | 105 | Original BCI2000 DAT headers give 256 Hz. DAT file lengths after header and state bytes agree with the EDF sample counts. The converted EDF incorrectly describes the entire file as one second. Only replace that exact derived value when its provenance and missing sampling rate also match. |
| on007028 | 3 | BrainVision sample interval, channel count and float32 payload size. |
| on007822 | 99 | EEGLAB array dimensions agree with the sampling rate, channel, trial and point fields. For 66 epoched files sum the stored epochs. |

No recording or participant data are included. Recheck against source
headers before updating a measurement. Remove the entry when ordinary
digestion consistently reproduces the same measurements.
