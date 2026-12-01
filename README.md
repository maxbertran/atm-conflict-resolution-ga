# Air traffic conflict resolution with a genetic algorithm

ATM-SESAR project, group 6.

**Authors:** Max Bertran, Gerard Artó, Mateu Palomar

A genetic algorithm looks for one speed change and one heading change per aircraft
so that no pair of aircraft gets closer than 5 NM (and less than 1000 ft apart
vertically). The code follows the structure of the course example of a genetic
algorithm (fitness, selection, mutation, crossover, next generation).

## Files

| File | What it does |
|---|---|
| `geneticATC.py` | Simulator and genetic algorithm |
| `experiments.py` | Runs the experiments of the four hypotheses |
| `make_case6.py` | Generates our flight plans (CASE6) |
| `CASE6/` | Our case: 6 aircraft, 300 s |
| `CASE0/` | Case given in the course, used as control: 5 aircraft, 300 s |

## How to run

```
pip install -r requirements.txt

python geneticATC.py CASE6          # one run
python geneticATC.py CASE6 60       # repeated runs during 60 s, keeps the best

python experiments.py               # all experiments, results in results/
python experiments.py H1            # only one: budget, H1, H2, H3, H4
python experiments.py H1 10         # quick test with 10 runs instead of 100
```

The parameters (population, generations, selection, weights, random seed) are at the
top of `geneticATC.py`. A run with the same seed and parameters gives the same result.

## Input data

Each case is a folder with one file per aircraft (`AC0.csv`, `AC1.csv`, ...) and one
row per second:

`ToA(s), ICAO, Lat(deg), Lon(deg), Alt(ft), EWV(kts), NSV(kts), VR(ft/min), HDG(deg), Roll(deg), Pitch(deg)`

The simulator assumes straight flight at constant speed.

## Model in short

- **Chromosome:** two genes of 3 bits per aircraft (speed: -30 to +30 kt, heading: -15 to +15 degrees).
- **Fitness (lower is better):** `F = A*2^N + B*M + B*sum(0.1*|dv|/30 + 0.3*|dpsi|/15)`,
  with N pairs in conflict and M aircraft changed.
- **Selection:** tournament ("jungle"), truncation ("lion king") or rank roulette ("lottery").
