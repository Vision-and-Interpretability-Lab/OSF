#!/bin/bash
set -e
python3 -m pytest -q
python3 -m src.experiments --seed 11 --config configs/pilot.json --out results/seed11
for s in 23 37 51 71; do
  python3 -m src.experiments --seed "$s" --config configs/pilot.json --out "results/seed$s"
done
python3 -m src.plot --input results --out results/summary
