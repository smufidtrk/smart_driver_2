# How accuracy is measured

## Data

Four recordings, each with 8 antennas (2 Zircons x 4 ports), 6 zones, 48 labelled tags (8 in every zone) and 3 runs of 120 s (30 s per antenna) at 25 dBm:
aisle corner + lib (`data_dry_car4`), aisle middle + lib, wall middle + lib, wall corner + lib; a fifth recording, wall corner + lib with the boxes turned from front to top (`data_wall_corner_boxtop`), is analysed separately. Four zones have antennas; the two far zones (far left, far right) have none. Ground truth is the sheet `docs/ground_truth.png`, stored in `run/labels/layout6_sheet.json` (far left 055-062, new left 073-081 without 078, left 199-206, right 207-215 without 212, new right 082-089, far right 063-070) with each tag's front or back row in `run/labels/tag_positions_sheet.json`. Tags 0212, 0216 and 0261 are heard in every recording but are not on the sheet and are left out of every test. An earlier version of the labels had far left as 056-063 and far right as 064-070 (so tag 0063 was in the wrong zone and 0055 was left out); it is kept as `labels/layout6_user_OLD.json`.

## Tests

- **Hidden tag.** Tags are split into 16 random folds. For each fold the model trains on the other tags (all their runs) and is asked about the held-out tags. The model never sees a held-out tag's zone.
- **Fully blind.** Hold out one run; train on the other two runs using only 3/4 of the tags; test the held-out run on the other 1/4 of the tags (4 tag folds). Neither the run nor the tags were seen.
- **Per tag and per scan.** Per tag combines a tag's three runs (the mean probability) into one answer. Per scan scores every run on its own, which is closer to real use and a little lower.
- **Four zones and six zones.** Four zones keep only tags in zones with antennas (32 tags); six zones add the two far zones (48 tags).
- **Repeats.** Each test is repeated with 5 random fold splits; the spread between splits is 1 to 3 points. The 95% range shown is a Wilson interval from the number of tags (32 or 47) and is the honest uncertainty: 10 to 15 points.
- **Shuffled control.** The same fully blind test with random zone labels; luck alone scores at most about 20% to 41%.
- **Plain rule baselines.** The zone whose antennas hear the tag loudest, on calibrated readings (the fair baseline) and on raw dBm (much worse for aisle corner).

## Robustness tests (simulated damage on the real recordings)

Readings of the raw aggregates are altered on purpose: power -6 dB with half the reads; power +5 dB; per-antenna gain error of +-3 dB; one Zircon dead; one random antenna lost per tag; half the reads; orientation-like noise; 40% of readings with a 6 to 12 dB reflection error; heavy rotation (6 dB per reading, a 4 dB per-tag shift, 25% of readings lost); reflections with rotation; strong reflections (70% of readings, 8 to 15 dB). Power, gain and read-count cases are cancelled by the calibration by design, so they are not a finding. The damage is random, so compare models only within one table. A real fewer-reads test (`reads_test.py`) cuts reads from the raw logs instead.

## Cross-layout test

Train on three recordings and test on the fourth with unseen tags (4 tag folds). The same 48 physical tags appear in all four recordings, which is why the tag-folding is applied.

## Caveats

1. 48 tags, one car, a few sessions: all four layouts' 95% ranges overlap, so their order is a best estimate, not a proven order.
2. The aisle corner recording was captured differently from the others (its left Zircon has about 2.5 times fewer reads than its right); the three newer recordings were captured by the run script with both Zircons balanced.
3. Wall corner antennas 3 and 5 have about 150 reads per run against 600 to 1100 for the others: a hardware or mounting fault, not a property of the layout.
4. Tag orientation, a different day, a loaded car, and a larger rig have not been tested on real data.
5. The ground truth was corrected to the sheet (tags 0055 and 0063 moved). The audited layout tests, the per-tag tables and the antenna-type tests were re-run with the corrected labels; the damage, feature, model-type, reads, cross-layout, extra-statistics, main-app-feature and adaptive-model tests were run with the earlier labels (47 tags, two far-zone tags differ), which cannot change their four-zone conclusions.
6. The median RSSI is the median of all reads (an earlier version used the median of the last 8). The layout and antenna-type results were re-run with it and moved by 2 points or less; the damage, feature, model-type, reads and cross-layout tests were run with the earlier median.
