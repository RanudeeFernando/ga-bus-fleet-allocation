"""Genetic algorithms that search for the best bus plan for one planning week.

run_ga      normal GA: lowest passenger cost using no more bus-hours than MTA
run_nsga2   NSGA-II: trade-off between running cost and passenger cost

A chromosome is a bus plan: 90 whole numbers, one per route and time block. Every new
plan is repaired so that it stays inside the gene ranges, the fleet limit in each block
and (normal GA only) MTA's bus-hours.
"""
import random

import numpy as np
import pandas as pd
from deap import base, creator, tools

from src.fitness import BusPlanCost

POPULATION = 200               # a multiple of 4, as NSGA-II's selection needs
GENERATIONS = 400
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.3            # chance that a plan is mutated
MOVES_PER_MUTATION = 3         # buses moved from one slot to another in one mutation
TOURNAMENT_SIZE = 3
ELITES = 2                     # best plans copied unchanged into the next generation

creator.create("LowestCost", base.Fitness, weights=(-1.0,))
creator.create("LowestCosts", base.Fitness, weights=(-1.0, -1.0))
creator.create("Plan", list, fitness=creator.LowestCost)
creator.create("TradeOffPlan", list, fitness=creator.LowestCosts)


class Limits:
    """Gene ranges, fleet limit and bus-hours limit, with the repair step."""

    def __init__(self, slots: pd.DataFrame, hours: np.ndarray, limit_bus_hours: bool):
        self.low, self.high = slots["gene_min"].tolist(), slots["gene_max"].tolist()
        self.hours = hours.astype(int).tolist()
        self.mta_plan = [max(1, round(b)) for b in slots["mta_buses"]]
        blocks = slots["block"].tolist()
        self.slots_in_block = [[i for i, b in enumerate(blocks) if b == name] for name in dict.fromkeys(blocks)]
        self.fleet = max(sum(self.mta_plan[i] for i in block) for block in self.slots_in_block)
        self.bus_hours = self.used_hours(self.mta_plan) if limit_bus_hours else None

    def used_hours(self, plan: list) -> int:
        return sum(buses * hours for buses, hours in zip(plan, self.hours))

    def repair(self, plan: list) -> list:
        """Clip to the gene ranges, then remove random buses until every limit is met."""
        plan[:] = [min(max(buses, lo), hi) for buses, lo, hi in zip(plan, self.low, self.high)]
        for block in self.slots_in_block:
            extra = sum(plan[i] for i in block) - self.fleet
            while extra > 0:
                i = random.choice(block)
                if plan[i] > self.low[i]:
                    plan[i] -= 1
                    extra -= 1
        if self.bus_hours is not None:
            extra = self.used_hours(plan) - self.bus_hours
            while extra > 0:
                i = random.randrange(len(plan))
                if plan[i] > self.low[i]:
                    plan[i] -= 1
                    extra -= self.hours[i]
        return plan

    def random_plan(self) -> list:
        return self.repair([random.randint(lo, hi) for lo, hi in zip(self.low, self.high)])


def mutate(plan: list) -> None:
    """Add a bus to one random slot and take one from another, a few times. The repair
    step then removes any bus that breaks a limit."""
    for _ in range(random.randint(1, MOVES_PER_MUTATION)):
        plan[random.randrange(len(plan))] += 1
        plan[random.randrange(len(plan))] -= random.randint(0, 1)


def copy_plan(plan: list) -> list:
    """Copy of a plan without its old fitness."""
    return type(plan)(plan)


def make_children(parents: list, limits: Limits) -> list:
    """Uniform crossover, mutation and repair."""
    children = [copy_plan(p) for p in parents]
    for a, b in zip(children[::2], children[1::2]):
        if random.random() < CROSSOVER_RATE:
            tools.cxUniform(a, b, indpb=0.5)
    for child in children:
        if random.random() < MUTATION_RATE:
            mutate(child)
        limits.repair(child)
    return children


def run_ga(slots: pd.DataFrame, cost: BusPlanCost, seed: int,
           generations: int = GENERATIONS) -> tuple[np.ndarray, list[float]]:
    """Best plan found and the best passenger cost after each generation."""
    random.seed(seed)
    limits = Limits(slots, cost.hours, limit_bus_hours=True)

    def evaluate(plans: list) -> None:
        for plan, value in zip(plans, cost.passenger_cost(np.array(plans))):
            plan.fitness.values = (value,)

    population = [creator.Plan(limits.random_plan()) for _ in range(POPULATION)]
    evaluate(population)
    history = []
    for _ in range(generations):
        elites = tools.selBest(population, ELITES)
        parents = tools.selTournament(population, POPULATION, TOURNAMENT_SIZE)
        children = make_children(parents, limits)
        evaluate(children)
        population = elites + tools.selBest(children, POPULATION - ELITES)
        history.append(min(plan.fitness.values[0] for plan in population))
    return np.array(tools.selBest(population, 1)[0]), history


def run_nsga2(slots: pd.DataFrame, cost: BusPlanCost, seed: int,
              generations: int = GENERATIONS) -> pd.DataFrame:
    """The trade-off plans (Pareto front), cheapest to run first."""
    random.seed(seed)
    limits = Limits(slots, cost.hours, limit_bus_hours=False)

    def evaluate(plans: list) -> None:
        array = np.array(plans)
        for plan, *values in zip(plans, cost.running_cost(array), cost.passenger_cost(array)):
            plan.fitness.values = values

    population = [creator.TradeOffPlan(limits.random_plan()) for _ in range(POPULATION)]
    evaluate(population)
    population = tools.selNSGA2(population, POPULATION)        # also sets the crowding distance
    for _ in range(generations):
        children = make_children(tools.selTournamentDCD(population, POPULATION), limits)
        evaluate(children)
        population = tools.selNSGA2(population + children, POPULATION)

    front = tools.sortNondominated(population, POPULATION, first_front_only=True)[0]
    table = pd.DataFrame({"running_cost": [p.fitness.values[0] for p in front],
                          "passenger_cost": [p.fitness.values[1] for p in front],
                          "plan": [np.array(p) for p in front]})
    return table.drop_duplicates("running_cost").sort_values("running_cost", ignore_index=True)
