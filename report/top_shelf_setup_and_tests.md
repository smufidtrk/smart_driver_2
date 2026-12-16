# Top shelf, three Zircons, one antenna per zone (15 December 2026)

This note describes the rig and the three recordings made on 15 December on the **top shelf, passenger side** of the test truck, and how the data was analysed. All numbers come from the files in this commit. Things I was told but could not check from the data are marked as such, and open questions are at the end.

## 1. Setup

- **Gateway:** `001f7b3fdf34` (wifi 172.16.22.147), driven by `/usr/local/bin/rawlive_runs.sh <runs> <seconds> <dBm>`. Each run restarts the app, then all three Zircons record at once.
- **Shelf:** top shelf (shelf 0) of the package car, passenger side, six zones of 1.5 ft each, numbered 1 to 6 left to right from the cab end (from the box list `_comment`).
- **Tags:** 72 tags, 12 per zone. The ground truth sheet has three blocks per zone ("TOP SHELF", "BACK 2", "BACK 3", four tags each). The sheet lists zone 6 on the left and zone 1 on the right. In the model code zones 1 to 6 are named FL, NL, L, R, NR, FR.
- **Labels:** facing front in all three recordings (as told to me).
- **Zircons and antennas.** One antenna per zone, intended as one facing left and one facing right per board:

| Zircon | MAC | Zones | Port to zone, as the data shows |
|---|---|---|---|
| 1 | EF:5E:7A:60:C6:AA | 1/2 | port 2 reads zone 2; port 3 reads zone 1; port 1 reads nothing |
| 2 | D8:F0:9C:A0:F7:85 | 3/4 | port 1 reads mostly zone 3; port 2 reads zone 3 more than zone 4 (intended zone 4) |
| 3 | C5:39:7E:E5:21:F5 | 5/6 | port 1 reads zone 5; port 2 reads zone 6 |

- **Antenna numbers in the analysis:** the converter numbers D8:F0 ports 1-4 as antennas 1-4, EF:5E as 5-8 and C5:39 as 9-12. The antenna-to-zone map used is `L,R,R,R,NL,NL,FL,FL,NR,FR,NR,FR` (ports with no antenna are filler and carry no reads).
- **Box list:** the gateway file `smart_driver_boxes.json` was a copy of `smart_driver_boxes_3zircons.json` (restored by me at 21:55, it had gone missing). It scans EF:5E in the order ports 2, 3 and the other two boards in the order 1, 2. Its comment still assigns EF:5E to zones 1/2 and C5:39 to zones 5/6, which matches the corrected ground truth.

## 2. Recordings

Each recording is 3 runs of about 165 s. A run takes the Zircon about 160 s for its ports.

| Name | Date, time (UTC) | Power | Reads per run (EF:5E / D8:F0 / C5:39) | Archive |
|---|---|---|---|---|
| `top_front` | 15 Dec 21:55 | 25 dBm | about 520-620 / 2,010-2,150 / 2,030-2,190 | `20261215_215526_complete` |
| `top_front2` | 15 Dec 22:50 | 25 dBm | about 740-850 / 2,500-2,820 / 2,170-2,310 | `20261215_225041_complete` |
| `top_front27` | 15 Dec 23:40 | 27 dBm | about 470-620 / 2,150-2,280 / 2,320-2,430 | `20261215_234018_complete` |

All runs finished normally. No early finish and no board dropped out.

## 3. Results

Scored per tag, 16 folds, 3 seeds, a tag's answer being the zone with the highest probability averaged over its runs (`analysis/score_tags.py`, run from the `run` folder).

| Recording | Zone 1 antenna | Six-zone score |
|---|---|---|
| `top_front` (25 dBm) | none read (port 3 had no reads in this test) | 61.5% (five zones with an antenna: 69.7%) |
| `top_front2` (25 dBm) | port 3 | 69.6% |
| `top_front27` (27 dBm) | port 3 | 75.6% |

Per zone (six-zone scoring):

| Zone | 25 dBm (`top_front2`) | 27 dBm |
|---|---|---|
| 1 (FL) | 72% | 69% |
| 2 (NL) | 53% | 72% |
| 3 (L) | 58% | 50% |
| 4 (R) | 67% | 81% |
| 5 (NR) | 70% | 94% |
| 6 (FR) | 100% | 89% |

Observations:
- In `top_front`, zone 1 had no working antenna and scored 26%. Zone 5 and 6 tags were often confused with it.
- Port 1 of EF:5E read nothing in every recording.
- EF:5E gives the weakest signal (median about -46 dBm on port 3) and about a third of the reads of the other boards. At 27 dBm it read less than at 25 dBm (port 2: 258-349 against 475-533 reads per run). I do not know why.
- D8:F0 port 2 read about 670 times per run in `top_front` and about 1,100 in `top_front2`, so something changed on that board between the two. Not known what.
- Only three runs per power level, so zone-level differences of a few points are within noise. The overall gain from 25 to 27 dBm is more reliable than any single zone.

## 4. Things that went wrong, for the record

- The first start of the 25 dBm recording stopped immediately because `smart_driver_boxes.json` was missing on the gateway. Restored from `smart_driver_boxes_3zircons.json`.
- The first ground truth I used had the zone order reversed (zone 1 and zone 6 swapped). The corrected labels are in `labels/toptruck_layout6_gt1.json` and all scores above use it. The first-pass numbers happened to be identical because it was only a relabelling.
- Before the connection checks, Zircon 2 did not answer for two rounds of checks. It answered once the user powered it again. Cause unknown.
- A gateway script I had not started was seen at 23:15:56 (25 dBm). It had ended by 23:40 with no data, and I started the 27 dBm recording after that.

## 5. Where things are

| What | Path |
|---|---|
| Raw gateway archives | `logs/truck/gateway_out/20261215_*_complete/` |
| Converted logs | `logs/truck/top_front{,2,27}_{L,R,M}_R{1,2,3}.txt` (L = D8:F0, R = EF:5E, M = C5:39) |
| Labels | `zircon_zone_model/zircon_zone_model/run/labels/toptruck_layout6_gt1.json` |
| Datasets | `zircon_zone_model/zircon_zone_model/run/data_top_front{,2,27}/` |
| Scores | `analysis/out/score_tags_data_top_front{,2,27}_{4,6}.json` |

Pipeline: gateway run, then `analysis/rawlive_to_log.py` with `D8:F0... EF:5E... --third C5:39...`, then `prep_layout.py` (`--ant-zones L,R,R,R,NL,NL,FL,FL,NR,FR,NR,FR`), then `analysis/score_tags.py --six --seeds 3`. The `prep_layout.py` diagnostic printout crashes on an antenna with no reads, after the dataset has been written. It does not affect the data.

## 6. Answers from the user (15 December, after this note was first committed)

1. **Antennas:** the green antenna, mounted on the wall of the package car, one antenna per zone on the top shelf. So this rig is the package car. Earlier sections of this note say "truck" because the gateway box list calls it that.
2. **Labels front and boxes:** the number of boxes and which tag is on which box are in the ground truth sheet (three blocks per zone, four tags each; the image the user shared on 15 December).
3. **EF:5E:** the antenna change on EF:5E was made just before the last two recordings (`top_front2`, 25 dBm, and `top_front27`, 27 dBm), which scored 69.6% and 75.6%. That explains why port 3 had no reads in `top_front`.
4. **D8:F0 port 2:** nothing was changed on that reader. Its read count went from about 670 to about 1,100 per run anyway, so the increase is unexplained. Run-to-run variation, the box-list scan order or the restart in between are possible but unchecked.
5. **Box list:** EF:5E on ports 2 and 3 stays as the setup for now.
6. **Next tests:** other label orientations with the same setup.
