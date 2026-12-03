# Results (audited)

All numbers: 8 antennas, 48 tags (8 per zone; 32 in the four zones with antennas), 3 runs, current flat model, mean of 5 random fold splits; the median RSSI is the median of all reads. Read PROTOCOL.md first. "95% range" is from the number of tags and is wide.

## 1. The four layouts, ranked

| Rank | Layout | 4 zones: hidden tag, per tag (95% range) | 4 zones: per scan | 4 zones: fully blind | 6 zones: hidden tag, per tag | 6 zones: per scan | 6 zones: fully blind | Plain rule, 4 zones (calibrated, per tag) | Plain rule on raw dBm, 4 zones, per scan |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Aisle corner + lib | 96% (83% to 99%) | 91% | 90% | 80% | 76% | 75% | 97% | 72% |
| 2 | Wall middle + lib | 94% (81% to 99%) | 94% | 93% | 70% | 69% | 68% | 94% | 93% |
| 3 | Wall corner + lib | 86% (70% to 94%) | 82% | 87% | 71% | 69% | 69% | 84% | 84% |
| 4 | Aisle middle + lib | 82% (66% to 92%) | 83% | 82% | 66% | 66% | 67% | 81% | 79% |


Ranked by the average of the four main numbers (four and six zones, hidden tag and fully blind). The ranges overlap, so the order is a best estimate, not a proven order.

## 2. All 48 tags, fully blind

Each tag tested 15 times per layout (3 runs x 5 random splits), never seen in training. OK = right in at least half of the tests (percentage when under 90%); X = wrong in most, with the zone named most often and the share right.

| Tag | True zone | Aisle corner + lib | Aisle middle + lib | Wall middle + lib | Wall corner + lib |
|---|---|---|---|---|---|
| 0055 | FL | X NL (40% right) | OK (60%) | X NL (33% right) | X NL (20% right) |
| 0056 | FL | OK (86%) | OK (86%) | OK (73%) | OK (73%) |
| 0057 | FL | X FR (0% right) | OK (80%) | OK (80%) | OK |
| 0058 | FL | X NL (13% right) | X FR (26% right) | X FR (40% right) | OK |
| 0059 | FL | OK (60%) | OK | X FR (46% right) | OK |
| 0060 | FL | OK (73%) | X NL (40% right) | X NL (26% right) | OK (86%) |
| 0061 | FL | OK | OK (86%) | OK (73%) | OK |
| 0062 | FL | OK (73%) | OK (66%) | X FR (33% right) | X FR (13% right) |
| 0073 | NL | X FL (26% right) | OK (66%) | X FL (0% right) | OK (73%) |
| 0074 | NL | OK (80%) | X FL (0% right) | OK (60%) | OK |
| 0075 | NL | OK | OK | OK | OK |
| 0076 | NL | OK (53%) | OK | X FL (13% right) | OK (80%) |
| 0077 | NL | OK | OK | X L (6% right) | X L (26% right) |
| 0079 | NL | OK | OK (86%) | OK | OK (60%) |
| 0080 | NL | OK | OK | OK (60%) | OK |
| 0081 | NL | OK (60%) | OK | OK | X FL (20% right) |
| 0199 | L | OK | OK | OK | OK |
| 0200 | L | OK | X NL (0% right) | OK | X FR (46% right) |
| 0201 | L | OK | OK | OK | X R (33% right) |
| 0202 | L | OK | OK (66%) | OK | X FR (40% right) |
| 0203 | L | OK | OK (80%) | OK | OK |
| 0204 | L | OK (86%) | OK | OK | OK (60%) |
| 0205 | L | OK | OK | OK | OK |
| 0206 | L | OK (60%) | OK | OK | OK (80%) |
| 0207 | R | OK | X NL (20% right) | OK | OK |
| 0208 | R | OK | OK | OK | OK (60%) |
| 0209 | R | OK | OK | OK | OK |
| 0210 | R | OK | OK | OK | OK |
| 0211 | R | OK | OK | OK | OK |
| 0213 | R | OK (66%) | X NR (40% right) | OK | OK |
| 0214 | R | OK (66%) | X FR (13% right) | OK | OK |
| 0215 | R | OK | OK | OK | OK |
| 0082 | NR | OK | OK (53%) | X FR (33% right) | OK (80%) |
| 0083 | NR | X FR (20% right) | X FR (46% right) | OK (60%) | OK |
| 0084 | NR | OK | OK | X FR (46% right) | OK (73%) |
| 0085 | NR | OK (60%) | X R (0% right) | OK | X R (0% right) |
| 0086 | NR | OK | OK | OK (86%) | X FR (46% right) |
| 0087 | NR | OK | OK (86%) | OK (80%) | OK (66%) |
| 0088 | NR | X R (0% right) | X FR (13% right) | X FR (13% right) | X FR (20% right) |
| 0089 | NR | OK | OK (60%) | OK | OK |
| 0063 | FR | OK (60%) | OK (86%) | X FL (40% right) | OK (80%) |
| 0064 | FR | OK (86%) | OK | X NR (26% right) | X NR (0% right) |
| 0065 | FR | OK (86%) | OK | X NR (13% right) | OK (73%) |
| 0066 | FR | OK | X NR (46% right) | OK | OK (73%) |
| 0067 | FR | X R (0% right) | X NR (0% right) | X FL (13% right) | X L (46% right) |
| 0068 | FR | OK (73%) | X FL (0% right) | OK (60%) | X R (13% right) |
| 0069 | FR | OK (53%) | X NR (26% right) | OK | OK |
| 0070 | FR | OK (73%) | X NR (6% right) | X NR (13% right) | X NR (0% right) |


| Layout | Tags right in most tests | In zones with antennas | In far zones with no antenna |
|---|---|---|---|
| Aisle corner + lib | 41 of 48 | 29 of 32 | 12 of 16 |
| Wall middle + lib | 32 of 48 | 26 of 32 | 6 of 16 |
| Wall corner + lib | 34 of 48 | 24 of 32 | 10 of 16 |
| Aisle middle + lib | 33 of 48 | 24 of 32 | 9 of 16 |


Tags wrong in all four layouts: 0088, 0067. Most mistakes are in the far zones, which have no antenna.


## 2b. The 16 far-zone tags (no antenna of their own)

Far left (055-062) and far right (063-070). Fully blind, 15 tests per tag per layout. The row is the tag's row on the sheet (front or back). The errors are mostly the neighbouring zone.

| Tag | Zone | Row | Aisle corner + lib | Aisle middle + lib | Wall middle + lib | Wall corner + lib |
|---|---|---|---|---|---|---|
| 0055 | FL | front | X NL (40%) | OK 60% | X NL (33%) | X NL (20%) |
| 0056 | FL | front | OK 86% | OK 86% | OK 73% | OK 73% |
| 0057 | FL | front | X FR (0%) | OK 80% | OK 80% | OK 93% |
| 0058 | FL | front | X NL (13%) | X FR (26%) | X FR (40%) | OK 100% |
| 0059 | FL | back | OK 60% | OK 100% | X FR (46%) | OK 100% |
| 0060 | FL | back | OK 73% | X NL (40%) | X NL (26%) | OK 86% |
| 0061 | FL | back | OK 100% | OK 86% | OK 73% | OK 100% |
| 0062 | FL | back | OK 73% | OK 66% | X FR (33%) | X FR (13%) |
| 0063 | FR | front | OK 60% | OK 86% | X FL (40%) | OK 80% |
| 0064 | FR | front | OK 86% | OK 100% | X NR (26%) | X NR (0%) |
| 0065 | FR | front | OK 86% | OK 100% | X NR (13%) | OK 73% |
| 0066 | FR | front | OK 93% | X NR (46%) | OK 93% | OK 73% |
| 0067 | FR | back | X R (0%) | X NR (0%) | X FL (13%) | X L (46%) |
| 0068 | FR | back | OK 73% | X FL (0%) | OK 60% | X R (13%) |
| 0069 | FR | back | OK 53% | X NR (26%) | OK 93% | OK 93% |
| 0070 | FR | back | OK 73% | X NR (6%) | X NR (13%) | X NR (0%) |
| **right in most tests** |  |  | **12 of 16** | **9 of 16** | **6 of 16** | **10 of 16** |
| **share of all tests right** |  |  | **61%** | **57%** | **48%** | **60%** |


## 2c. Wall corner + lib with the boxes turned from front to top

| Recording | 4 zones: hidden tag, per tag | 4 zones: per scan | 4 zones: fully blind | 6 zones: hidden tag, per tag | 6 zones: per scan | 6 zones: fully blind |
|---|---|---|---|---|---|---|
| boxes facing front | 86% | 82% | 87% | 71% | 69% | 69% |
| boxes turned to the top | 78% | 76% | 76% | 66% | 61% | 62% |


With the boxes turned, antenna 2 hears the left zone loudest and antenna 3 the right zone loudest (the zone map for the plain rule is wrong for them; the model is not affected). The weak antennas 3 and 5 stay weak, so it is not the box angle.


## 2d. The hand-built antenna (single-antenna runs, 60 s, 3 trials; reads per 30 s)

| Run | Faces | Level on its zone | Margin over next zone | Separation vs all | Separation vs neighbour | Own tags heard | Reads per tag per 30 s |
|---|---|---|---|---|---|---|---|
| Aisle middle, left board port 4 | L | -31.3 dBm | 8.1 dB | 0.99 | 0.98 | 100% | 22.8 |
| Aisle middle, right board port 3 | R | -34.0 dBm | 6.6 dB | 0.91 | 0.85 | 100% | 17.4 |
| Aisle middle, right board port 3 (rerun) | R | -35.5 dBm | 5.3 dB | 0.88 | 0.79 | 100% | 14.3 |
| Aisle middle, left board port 4 (port-4 setup) | L | -38.4 dBm | 5.5 dB | 0.87 | 0.75 | 100% | 25.6 |
| Aisle middle, right board port 4 (port-4 setup) | R | -39.3 dBm | 4.9 dB | 0.88 | 0.79 | 100% | 23.4 |
| Wall middle, left board port 3 | R | -45.3 dBm | 3.1 dB | 0.73 | 0.60 | 67% | 4.2 |
| Wall middle, right board port 4 | R | -37.0 dBm | 9.0 dB | 0.99 | 0.97 | 100% | 19.8 |
| (standard) aisle middle + lib: antenna 3 (named, L) |  | -32.3 dBm | 11.1 dB | 0.94 | 0.88 | 100% | 26.3 |
| (standard) aisle middle + lib: antenna 4 (lib, L) |  | -32.5 dBm | 8.3 dB | 0.95 | 0.92 | 100% | 25.8 |
| (standard) aisle middle + lib: antenna 5 (named, R) |  | -39.8 dBm | 8.1 dB | 0.93 | 0.85 | 100% | 22.0 |
| (standard) aisle middle + lib: antenna 6 (lib, R) |  | -35.8 dBm | 7.5 dB | 0.86 | 0.79 | 100% | 25.1 |
| (standard) wall middle + lib: antenna 3 (named, L) |  | -36.2 dBm | 11.8 dB | 0.98 | 0.96 | 100% | 27.8 |
| (standard) wall middle + lib: antenna 4 (lib, L) |  | -32.0 dBm | 12.3 dB | 0.98 | 0.97 | 100% | 23.9 |
| (standard) wall middle + lib: antenna 5 (named, R) |  | -34.4 dBm | 15.5 dB | 1.00 | 1.00 | 100% | 28.9 |
| (standard) wall middle + lib: antenna 6 (lib, R) |  | -34.9 dBm | 9.1 dB | 0.93 | 0.90 | 100% | 25.5 |


Single-antenna signal measures only; not tested inside the model. At its best it matches the standard antennas (0.99 / 0.97 to 0.98); it varies a lot with position and port, and the wall-middle left port 3 run is poor.

## 3. Each antenna type alone (one antenna per zone) and together

Hidden tag, per tag.

| Layout | 4 zones: named alone | 4 zones: lib alone | 4 zones: both | 6 zones: named alone | 6 zones: lib alone | 6 zones: both |
|---|---|---|---|---|---|---|
| Aisle corner + lib | 84% | 86% | 96% | 65% | 69% | 80% |
| Aisle middle + lib | 85% | 71% | 82% | 66% | 40% | 66% |
| Wall middle + lib | 93% | 81% | 94% | 72% | 56% | 70% |
| Wall corner + lib | 75% | 77% | 86% | 71% | 58% | 71% |


## 4. Is one antenna per zone enough? (average over the damage cases)

| Layout | 4 zones: all 8 | 4 zones: named alone | 4 zones: lib alone | 6 zones: all 8 | 6 zones: named alone | 6 zones: lib alone |
|---|---|---|---|---|---|---|
| Aisle corner + lib | 91% | 81% | 80% | 69% | 59% | 65% |
| Aisle middle + lib | 82% | 78% | 70% | 60% | 60% | 50% |
| Wall middle + lib | 90% | 88% | 76% | 70% | 64% | 64% |
| Wall corner + lib | 81% | 74% | 73% | 67% | 65% | 55% |


In wall middle + lib one antenna per zone costs about 2 points under damage; in the other layouts the second antenna adds 4 to 10 points. A dead Zircon takes every setup to about half.


## 5. Fewer reads (cut from the raw logs, model retrained at that length; average of the four layouts)

| Condition | Reads per tag per antenna | 4 zones, hidden tag, per tag | 6 zones |
|---|---|---|---|
| full 30 s | 15.4 | 91% | 73% |
| first 15 s only | 8.2 | 87% | 71% |
| first 8 s only | 4.7 | 89% | 70% |
| first 4 s only | 2.7 | 88% | 69% |
| 50% of reads dropped | 8.1 | 89% | 70% |
| 80% of reads dropped | 3.7 | 90% | 73% |


A model trained on the full 30 s and tested on short windows scores the same (88% to 90% on four zones).


## 6. The main app model's feature ideas added to the POC model

Hidden tag, average of the four layouts. wcl = WCL coordinate over zone positions; share = zone-level shares of reads and power; rank = antenna ranks and gaps; sig = zone signature table learned from the training tags.

| Test | base | +wcl | +share | +rank | +sig | +all four |
|---|---|---|---|---|---|---|
| 4 zones, per tag | 90.6% | 91.8% | 91.0% | 90.6% | 89.5% | 89.5% |
| 4 zones, per scan | 87.5% | 89.7% | 90.0% | 88.0% | 88.9% | 88.8% |
| 6 zones, per tag | 73.4% | 73.1% | 73.1% | 73.4% | 71.8% | 71.8% |
| 6 zones, per scan | 70.5% | 70.8% | 70.5% | 70.8% | 69.9% | 70.7% |


## 7. More statistics for RSSI and seen count (88 extra features)

| Window | Zones | Base (260) | Extended (348) |
|---|---|---|---|
| full 30 s | 4 zones | 91% | 89% |
| full 30 s | 6 zones | 73% | 72% |
| first 8 s only | 4 zones | 90% | 88% |
| first 8 s only | 6 zones | 70% | 71% |


## 8. One model for all layouts (train on three recordings, test on the fourth, new tags)

| Layout tested | 4 zones: trained on the other 3 | 4 zones: own recording, fully blind | 6 zones: other 3 | 6 zones: own, fully blind | Shuffled control, 4 zones |
|---|---|---|---|---|---|
| Aisle corner + lib | 88% | 90% | 65% | 75% | 27% |
| Aisle middle + lib | 83% | 82% | 67% | 67% | 23% |
| Wall middle + lib | 93% | 93% | 73% | 68% | 20% |
| Wall corner + lib | 85% | 87% | 62% | 69% | 24% |


## 9. The adaptive model, zero-shot (trained on three recordings, tested on the fourth, per scan, window W=1)

| Test structure | Adaptive model | Plain rule |
|---|---|---|
| native, all 6 zones (47 tags) | 66% | 60% |
| only the 4 zones with antennas (32 tags) | 88% | 88% |
| 3 zones with antennas (24 tags) | 88% | 87% |
| one antenna per zone, named type (4 zones) | 85% | 84% |
| one antenna per zone, lib (4 zones) | 79% | 80% |
| 4 zones, the second zone has no antenna | 71% | 69% |
