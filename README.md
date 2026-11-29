# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". A single-file Python 3 program (standard library only) that
reads an irregularly sampled vibration series and classifies its underlying
trend, estimating the start of any lasting or temporary change.

## Usage

    MAKEFUN_INPUT_DIR=<dir with <id>.in> MAKEFUN_OUTPUT_DIR=<dir> python3 main.py

Each input file holds one JSON line, `{"timestamps": [...], "values": [...]}`,
elapsed days and positive amplitudes. Each output file holds one JSON line,
`{"label": ..., "onset_time": ...}`, with the label one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and `onset_time` a number for a change or `null`.

## Method

All work is in log10 amplitude, where multiplicative changes are additive.
Inactive floor readings are separated from active readings by the gap
between the low cluster and the active cluster. Glitches are removed with
a 5-point running median, readings are binned by day, and the level is
tracked with centred 7-day and 14-day running medians. A spike is looked
for directly in the unfiltered readings (a fully-recovered spike is
invisible to a split scan); other changes are found with a split scan on
the 14-day level, and the onset is where the filtered series first leaves
the early baseline. The brief's insufficient-data rules (fewer than 15
active readings, active span under 14 days, or a clear departure only in
the last few days) and confirmation support (6 readings spanning 10 days
before onset, 7 spanning 14 days at or after onset) are applied.

## Checks

Passes all 8 dev examples with the reference checker. A 30-case synthetic
stress suite (built to mimic the dev examples' cycles, gaps, floor blocks,
transients and glitches) passes 25/30; the remaining misses are slow,
accelerating rises whose early slope is near-invisible. A 30000-reading
case runs in about 0.17 s (limit 1.2 s per case), and output is
deterministic.
