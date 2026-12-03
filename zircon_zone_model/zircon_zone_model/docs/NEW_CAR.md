# Using it on a new car (any number of Zircons and zones)

`code/car_tools.py` takes a layout file, so nothing in the code depends on 2 Zircons, 6 zones or 8 antennas.

## 1. Describe the car: `car.json`

```json
{
 "zones": ["Z1", "Z2", "Z3"],
 "type_order": ["wall_middle", "lib"],
 "zircons": {
   "A": {"1": {"zone": "Z1", "type": "wall_middle"}, "2": {"zone": "Z1", "type": "lib"},
         "3": {"zone": "Z2", "type": "wall_middle"}, "4": {"zone": "Z2", "type": "lib"}},
   "B": {"1": {"zone": "Z3", "type": "wall_middle"}, "2": {"zone": "Z3", "type": "lib"}}
 }
}
```

- `zones`: in physical order along the car (neighbours are the zones next to each other in the list).
- `type_order`: antenna type order inside a zone; the named type first, lib last. The model was trained with that order.
- `zircons`: for each Zircon, what is on ports 1 to 4: the zone and the antenna type. Leave a port out if nothing is connected.

## 2. List the logs: `runs.json`

One entry per run, one log file per Zircon: `[{"A": "run1_A.txt", "B": "run1_B.txt"}, {"A": "run2_A.txt", "B": "run2_B.txt"}]`.

## 3. Prepare, predict, score

```
python ../code/car_tools.py prep    --layout car.json --runs runs.json --src raw_logs --out data_car
python ../code/car_tools.py predict --data data_car --model adaptive_model.pkl --out predictions.csv
python ../code/car_tools.py predict --data data_car --model adaptive_model.pkl --truth truth.csv --out predictions.csv
```

`prep` prints how many tags each antenna heard per run (check that every antenna hears tags). `predict` writes a CSV with the predicted zone, confidence, how many runs agree, an "unsure" flag below 70% confidence and the probability of every zone. With `--truth truth.csv` (columns `tag,zone`, tag = last 4 characters of the EPC) it also prints the accuracy with its 95% range, the result per zone, and the accuracy of the tags it was at least 90% sure about. `--tags tags.txt` keeps only the listed tags.

## 4. Retrain

`python ../code/car_tools.py train --out adaptive_model.pkl` trains on the four shipped recordings pooled (add `--exclude data_wall_middle_lib` to leave one out for a zero-shot test).

## What to expect and what is not proven

- Trained on three recordings, tested on the fourth with unseen tags, the adaptive model scored 88% on the zones with antennas (the same as a model trained on that layout itself) and 66% on all six zones including the two with no antenna.
- It has not been tested on a car of a different size or with tags in new orientations. Zones are assumed to be in one line.
- For a real accuracy figure: predict first, write the predictions down, and only then score against the ground truth, with at least 40 to 50 tags.
