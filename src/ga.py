"""
Genetic algorithms that search for the best bus plan for one planning week.

A chromosome is a bus plan of 90 whole numbers, one for each route and time block.

Algorithms:
- run_ga: the normal GA, which finds the lowest passenger cost within MTA's bus-hours
- run_nsga2: NSGA-II, which finds the trade-off between running cost and passenger cost

Every new plan is repaired to stay inside the gene ranges and the fleet limit. The normal GA
also keeps it within MTA's bus-hours.
"""
import random

import numpy as np
import pandas as pd
from deap import base, creator, tools

from src.fitness import BusPlanCost

# Plans in each generation (NSGA-II needs a multiple of 4)
POPULATION = 200
GENERATIONS = 400

# Chance that two parents are mixed, and chance that a plan is mutated
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.3

# Most bus moves in one mutation
MOVES_PER_MUTATION = 3

# Plans compared in each tournament
TOURNAMENT_SIZE = 3

# Best plans copied unchanged into the next generation
ELITES = 2

# DEAP types: one cost to minimise for the normal GA, two for NSGA-II
creator.create("LowestCost", base.Fitness, weights=(-1.0,))
creator.create("LowestCosts", base.Fitness, weights=(-1.0, -1.0))
creator.create("Plan", list, fitness=creator.LowestCost)
creator.create("TradeOffPlan", list, fitness=creator.LowestCosts)


class Limits:
    """Hold the gene ranges, fleet limit and bus-hours limit, and repair plans that break them."""

    def __init__(self, slots: pd.DataFrame, hours: np.ndarray, limit_bus_hours: bool):
        self.low, self.high = slots["gene_min"].tolist(), slots["gene_max"].tolist()
        self.hours = hours.astype(int).tolist()
        self.mta_plan = [max(1, round(b)) for b in slots["mta_buses"]]

        # Positions of the 15 routes in each time block
        blocks = slots["block"].tolist()
        self.slots_in_block = [[i for i, b in enumerate(blocks) if b == name] for name in dict.fromkeys(blocks)]

        # Fleet limit = MTA's buses in its busiest block, bus-hours limit = MTA's daily total
        self.fleet = max(sum(self.mta_plan[i] for i in block) for block in self.slots_in_block)
        self.bus_hours = self.used_hours(self.mta_plan) if limit_bus_hours else None

    def used_hours(self, plan: list) -> int:
        """Return the bus-hours that a plan uses in one weekday."""
        return sum(buses * hours for buses, hours in zip(plan, self.hours))

    def repair(self, plan: list) -> list:
        """Change a plan until it meets every limit."""
        # Keep every gene inside its range
        plan[:] = [min(max(buses, lo), hi) for buses, lo, hi in zip(plan, self.low, self.high)]

        # Remove random buses from any block that uses more than the fleet
        for block in self.slots_in_block:
            extra = sum(plan[i] for i in block) - self.fleet
            while extra > 0:
                i = random.choice(block)
                if plan[i] > self.low[i]:
                    plan[i] -= 1
                    extra -= 1

        # Remove random buses until the plan is within MTA's bus-hours
        if self.bus_hours is not None:
            extra = self.used_hours(plan) - self.bus_hours
            while extra > 0:
                i = random.randrange(len(plan))
                if plan[i] > self.low[i]:
                    plan[i] -= 1
                    extra -= self.hours[i]
        return plan

    def random_plan(self) -> list:
        """Return a random plan that meets every limit."""
        return self.repair([random.randint(lo, hi) for lo, hi in zip(self.low, self.high)])


def mutate(plan: list) -> None:
    """Add a bus to a random slot and sometimes take one from another, up to 3 times."""
    for _ in range(random.randint(1, MOVES_PER_MUTATION)):
        plan[random.randrange(len(plan))] += 1
        plan[random.randrange(len(plan))] -= random.randint(0, 1)


def copy_plan(plan: list) -> list:
    """Return a copy of a plan without its old fitness."""
    return type(plan)(plan)


def make_children(parents: list, limits: Limits) -> list:
    """Return new plans made by crossover, mutation and repair."""
    children = [copy_plan(p) for p in parents]

    # Uniform crossover: each gene has a 50% chance of being swapped
    for a, b in zip(children[::2], children[1::2]):
        if random.random() < CROSSOVER_RATE:
            tools.cxUniform(a, b, indpb=0.5)

    # Mutate some plans and repair all of them
    for child in children:
        if random.random() < MUTATION_RATE:
            mutate(child)
        limits.repair(child)
    return children


def run_ga(slots: pd.DataFrame, cost: BusPlanCost, seed: int,
           generations: int = GENERATIONS) -> tuple[np.ndarray, list[float]]:
    """Return the best plan found and the best fitness after each generation."""
    random.seed(seed)
    limits = Limits(slots, cost.hours, limit_bus_hours=True)

    def evaluate(plans: list) -> None:
        """Score each plan by its passenger cost."""
        for plan, value in zip(plans, cost.passenger_cost(np.array(plans))):
            plan.fitness.values = (value,)

    # Start from 200 random plans
    population = [creator.Plan(limits.random_plan()) for _ in range(POPULATION)]
    evaluate(population)
    history = []
    for _ in range(generations):
        # Keep the 2 best plans and fill the rest with the best children
        elites = tools.selBest(population, ELITES)
        parents = tools.selTournament(population, POPULATION, TOURNAMENT_SIZE)
        children = make_children(parents, limits)
        evaluate(children)
        population = elites + tools.selBest(children, POPULATION - ELITES)
        history.append(min(plan.fitness.values[0] for plan in population))
    return np.array(tools.selBest(population, 1)[0]), history


def run_nsga2(slots: pd.DataFrame, cost: BusPlanCost, seed: int,
              generations: int = GENERATIONS) -> pd.DataFrame:
    """Return the trade-off plans (Pareto front), with the cheapest to run first."""
    random.seed(seed)
    limits = Limits(slots, cost.hours, limit_bus_hours=False)

    def evaluate(plans: list) -> None:
        """Score each plan by its running cost and passenger cost."""
        array = np.array(plans)
        for plan, *values in zip(plans, cost.running_cost(array), cost.passenger_cost(array)):
            plan.fitness.values = values

    # Start from 200 random plans, ranked by front and crowding distance
    population = [creator.TradeOffPlan(limits.random_plan()) for _ in range(POPULATION)]
    evaluate(population)
    population = tools.selNSGA2(population, POPULATION)
    for _ in range(generations):
        # Parents and children compete for the 200 places
        children = make_children(tools.selTournamentDCD(population, POPULATION), limits)
        evaluate(children)
        population = tools.selNSGA2(population + children, POPULATION)

    # Keep the plans that no other plan beats on both costs
    front = tools.sortNondominated(population, POPULATION, first_front_only=True)[0]
    table = pd.DataFrame({"running_cost": [p.fitness.values[0] for p in front],
                          "passenger_cost": [p.fitness.values[1] for p in front],
                          "plan": [np.array(p) for p in front]})
    return table.drop_duplicates("running_cost").sort_values("running_cost", ignore_index=True)
