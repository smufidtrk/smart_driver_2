# The model

## The problem

Each Zircon reads tags through 4 antennas, one at a time (30 s each). For every tag and every antenna we only know: how many times it was read, and the RSSI of those reads. From that, name the 1.5 ft zone the tag is in.

## Pipeline (flat model, `zircon_v3.py`)

1. **Aggregate.** For each (antenna, tag) in one run: number of reads, peak, average, median and standard deviation of RSSI, all computed over every read of that antenna's turn (`prep_layout.py`; duplicate log lines are removed first).
2. **Calibrate per scan** (`normalise_scan`). For each antenna, shift all its tags so the median tag's peak sits at -40 dBm (median and average shift the same way), and scale read counts so the median tag has 50 reads. This cancels reader power, cable loss, antenna gain and global read-rate differences. It uses no zone labels.
3. **Describe the tag** with 260 features (see `FEATURES.md`): levels, read counts, how each antenna compares with every other, a rule score, power and read shares, spread, and a spike indicator.
4. **Classify.** Two classifiers each give a probability per zone and their probabilities are averaged:
   - HistGradientBoosting: 150 iterations, depth 3, learning rate 0.05, minimum 10 samples per leaf, L2 = 1.0.
   - Logistic regression on standardised features, C = 0.3.
5. **Answer.** A tag is scored in each run; its answer combines the probabilities over its runs (the mean) and takes the highest. Confidence is that highest probability. Below 70% the tag can be flagged "unsure".

## Training augmentation

Every training tag is used 7 times: unchanged; all antennas shifted by -3 dB; by +3 dB; per-antenna Gaussian noise (sigma 1.5 dB); two copies where one random antenna reads 4 to 9 dB too strong or too weak; one copy where one random antenna hears nothing. This makes the model expect imperfect readings.

## The plain rule (baseline)

After the same calibration, "the tag is in the zone whose antennas hear it loudest". It needs no training. It is the yardstick the model must beat (`zone_scorer.rule_predict`).

## The adaptive model (`adaptive_model.py`)

The flat model has one feature per antenna and per antenna pair, so it cannot move to another layout and would need about 63,000 features at 144 antennas. The adaptive model does not depend on antenna numbers:

1. A layout file lists the zones in physical order and each zone's antennas (a zone may have any number).
2. For each tag it finds the loudest zone and takes a window of one zone either side, with 2 antenna slots per zone.
3. The window is described with the same kind of features as above (levels, counts, pair differences, spread), plus flags for "this zone exists" and "this zone has antennas": 166 features.
4. The classifier predicts the offset of the true zone from the loudest one (-1, 0, +1), so the zone is the loudest zone plus the offset.
5. Training pools several recordings and randomly changes their structure (only one antenna per zone, a shorter chain of zones, a zone with no antenna), so the model does not rely on one layout.

Cost per tag is constant, whatever the size of the car. Zones are assumed to be in a single line; rows of zones (shelf levels) are not supported yet.

## What the results say about the models

- On the zones with antennas the calibrated plain rule is about as accurate as the flat model; the model wins on zones with no antenna, and when readings are damaged (reflections, rotated tags).
- HistGB, logistic regression and a small neural network are within a few points of each other on this small data.
- More statistics (quartiles, count-per-slice statistics, 88 extra features) did not help.
- The adaptive model, trained on three recordings and tested on a fourth with unseen tags, matched the flat model trained on the layout itself (88% against 88% on four zones).

## Relation to the main app model (rfid-v11 / trkfeatures.py, read only)

The main app model has things this POC does not: 36 per-zone scores of a two-stage rule algorithm as inputs, a WCL coordinate over zone positions, per-antenna ranks and gap ratios, zone-level summaries, a listening flag per antenna, a zone signature table, reference tags, and pooling of two cycles. `code/mainapp_test.py` tested four of these ideas on this rig (WCL coordinate over zone positions along the car, zone-level shares of reads and power, antenna ranks and gaps, and a zone signature table learned from the training tags): added to the 260 features, hidden tag, four zones, per tag, the average of the four layouts went from 90.6% to 91.8% (WCL coordinate), 91.0% (zone shares), 90.6% (ranks), 89.5% (signature) and 89.5% (all four); per scan from 87.5% to 89.7%, 90.0%, 88.0%, 88.9% and 88.8%. On six zones none helped (73.4% base, 71.8% to 73.4% with them). So on this rig they are worth at most about 2 points per scan on four zones, and they do not stack. The main app's much larger gains come from its own setting (36 zones in three dimensions, 80 antennas, strong cross-talk, a hand-calibrated rule with layout bonuses), where the plain peak-RSSI baseline is far weaker than it is on this small, clean rig.
