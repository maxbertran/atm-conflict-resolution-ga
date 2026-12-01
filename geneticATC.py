#!/usr/bin/env python
# Air traffic conflict resolution with a genetic algorithm (ATM-SESAR, group 6)
# Authors: Max Bertran, Gerard Artó, Mateu Palomar
# Same structure as the course example mochilaGenetic.py:
#   fitness, iter_mylist, mutation, crossover, nextgen and the main loop.
#
# Use:   python geneticATC.py CASE6          one run
#        python geneticATC.py CASE6 60       repeated runs during 60 seconds (keeps the best)

import glob
import math
import random
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- parameters
limit = 100              # number of generations
population_size = 100    # chromosomes in each generation
prob_crossover = 0.5     # probability of crossing the two parents
prob_mutation = 0.2      # probability of changing each gene
elite = 2                # best chromosomes copied unchanged to the next generation
selection = "jungle"     # "jungle" (tournament), "king" (lion king) or "lottery"

A = 10                   # weight of the conflicts            (to be announced)
B = 1                    # weight of the aircraft changed     (to be announced)
w_speed = 0.1            # extra cost of a speed change
w_heading = 0.3          # extra cost of a heading change
time_weight = 0          # hypothesis H3: 0 = off, 5 = add the seconds in conflict

seed = 1                 # random seed, to reproduce a run

SAFE_DISTANCE = 5        # NM, horizontal
SAFE_ALTITUDE = 1000     # ft, vertical (our proposal)

# A gene is a number from 0 to 7 (3 bits). Each aircraft has two genes.
SPEED_CHANGES = [-30, -20, -10, 0, 0, 10, 20, 30]      # knots
HEADING_CHANGES = [-15, -10, -5, 0, 0, 5, 10, 15]      # degrees (+ = to the right)

flights = []             # flight plans of the case, filled by load_case

# ---------------------------------------------------------------- simulator


def load_case(folder):
    """Reads the files AC0.csv, AC1.csv... and converts positions to nautical miles."""
    files = sorted(glob.glob(folder + "/AC*.csv"),
                   key=lambda name: int(name.split("AC")[-1].split(".")[0]))
    if not files:
        sys.exit("No AC*.csv files found in folder " + folder)
    tables = [pd.read_csv(name) for name in files]
    lat0 = np.mean([t['Lat(deg)'][0] for t in tables])
    seconds = min(len(t) for t in tables)
    flights.clear()
    for name, t in zip(files, tables):
        t = t.iloc[:seconds]
        if t['EWV(kts)'].nunique() > 1 or t['NSV(kts)'].nunique() > 1:
            print("Warning:", name, "does not fly in a straight line at constant speed")
        flights.append({
            'x': t['Lon(deg)'].to_numpy() * 60.04 * math.cos(math.radians(lat0)),
            'y': t['Lat(deg)'].to_numpy() * 60.04,
            'alt': t['Alt(ft)'].to_numpy(),
            'speed': math.hypot(t['EWV(kts)'][0], t['NSV(kts)'][0]),
        })
    trajectory.cache_clear()
    conflict_seconds.cache_clear()


@lru_cache(maxsize=None)
def trajectory(i, dv, dh):
    """Trajectory of aircraft i after changing its speed (dv) and heading (dh) at t = 0."""
    f = flights[i]
    k = (f['speed'] + dv) / f['speed']
    c, s = math.cos(math.radians(dh)), math.sin(math.radians(dh))
    east = f['x'] - f['x'][0]
    north = f['y'] - f['y'][0]
    x = f['x'][0] + k * (east * c + north * s)
    y = f['y'][0] + k * (north * c - east * s)
    return x, y


@lru_cache(maxsize=None)
def conflict_seconds(i, change_i, j, change_j):
    """Seconds during which aircraft i and j are too close (0 = no conflict)."""
    xi, yi = trajectory(i, *change_i)
    xj, yj = trajectory(j, *change_j)
    close = np.hypot(xi - xj, yi - yj) < SAFE_DISTANCE
    level = np.abs(flights[i]['alt'] - flights[j]['alt']) < SAFE_ALTITUDE
    return int(np.sum(close & level))


def decode(chromo):
    """Chromosome -> list of (speed change, heading change), one per aircraft."""
    return [(SPEED_CHANGES[chromo[2 * i]], HEADING_CHANGES[chromo[2 * i + 1]])
            for i in range(len(chromo) // 2)]


def evaluate(chromo):
    """Returns N (pairs in conflict), M (aircraft changed), T (seconds in conflict)
    and the extra cost of the size of the changes."""
    changes = decode(chromo)
    N = T = 0
    for i in range(len(changes)):
        for j in range(i + 1, len(changes)):
            secs = conflict_seconds(i, changes[i], j, changes[j])
            if secs > 0:
                N += 1
                T += secs
    M = sum(1 for change in changes if change != (0, 0))
    cost = sum(w_speed * abs(dv) / 30 + w_heading * abs(dh) / 15 for dv, dh in changes)
    return N, M, T, cost


# ---------------------------------------------------------------- support functions


def fitness(chromo):
    # larger is better (as in the course example), so we return -F
    N, M, T, cost = evaluate(chromo)
    F = A * 2 ** N + B * M + B * cost + time_weight * T / 300
    return -F


def select_parent(ranked):
    # ranked is the list of (fitness, chromosome), best first
    size = len(ranked)
    if selection == "jungle":      # the best of 2 taken at random
        one = ranked[random.randint(0, size - 1)]
        two = ranked[random.randint(0, size - 1)]
        return max(one, two)[1]
    if selection == "king":        # only the best 20 % can be parents
        return ranked[random.randint(0, max(2, size // 5) - 1)][1]
    if selection == "lottery":     # better position, more tickets
        return random.choices(ranked, weights=range(size, 0, -1))[0][1]
    sys.exit("Unknown selection: " + selection)


def iter_mylist(ranked, children):
    for individual in range(children):
        father = select_parent(ranked)
        mother = select_parent(ranked)
        yield (father, mother)


def mutation(chromosome, prob):
    mutated = list(chromosome)
    for index in range(len(mutated)):
        if random.random() < prob:
            mutated[index] = random.randint(0, 7)
    return mutated


def crossover(parents, prob):
    father, mother = parents
    child = father
    if random.random() < prob:
        index1 = random.randint(1, len(father) - 2)
        index2 = random.randint(1, len(father) - 2)
        if index1 > index2:
            index1, index2 = index2, index1
        child = father[:index1] + mother[index1:index2] + father[index2:]
    return child


def nextgen(fits, pa, pb):
    ranked = sorted(fits, reverse=True)
    newpopulation = [chro for points, chro in ranked[:elite]]
    for parents in iter_mylist(ranked, len(fits) - elite):
        child = crossover(parents, pa)
        child = mutation(child, pb)
        newpopulation.append(child)
    return newpopulation


def run_ga(run_seed):
    """One complete run of the genetic algorithm. Returns the best chromosome."""
    random.seed(run_seed)
    population = [[random.randint(0, 7) for i in range(2 * len(flights))]
                  for j in range(population_size)]
    counter = 0
    while counter < limit:
        evaluation = [(fitness(chro), chro) for chro in population]
        population = nextgen(evaluation, prob_crossover, prob_mutation)
        counter += 1
    return max(evaluation)[1]


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "CASE6"
    time_limit = float(sys.argv[2]) if len(sys.argv) > 2 else 0

    load_case(case)
    no_change = [3] * (2 * len(flights))
    print("{0}: {1} aircraft, {2} conflicts without changes".format(
        case, len(flights), evaluate(no_change)[0]))

    start = time.time()
    solution = run_ga(seed)
    runs = 1
    # with a time limit: new runs with new seeds while there is time for one more
    while time.time() - start + (time.time() - start) / runs < time_limit:
        candidate = run_ga(seed + runs)
        if fitness(candidate) > fitness(solution):
            solution = candidate
        runs += 1

    N, M, T, cost = evaluate(solution)
    print("Runs: {0}   time: {1:.1f} s".format(runs, time.time() - start))
    print("Best chromosome:", " ".join(format(gene, "03b") for gene in solution))
    for i, (dv, dh) in enumerate(decode(solution)):
        print("  AC{0}: speed {1:+d} kts, heading {2:+d} deg".format(i, dv, dh))
    print("Conflicts N = {0}   aircraft changed M = {1}".format(N, M))
    print("Our fitness F          = {0:.3f}".format(A * 2 ** N + B * M + B * cost))
    print("Common fitness A*2^N+B*M = {0}".format(A * 2 ** N + B * M))
