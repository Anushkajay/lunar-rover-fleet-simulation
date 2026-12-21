import os
import random
import numpy as np
import simpy
import matplotlib.pyplot as plt

# Save outputs in the main project folder
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Placeholder values, not official RASSOR specs
NUM_ROVERS = 3
SHIFT_S = 8 * 3600          # 8-hour shift
LOAD_KG = 20.0              # soil per trip
BATTERY_WH = 500.0
LOW_BATTERY = 0.25          # recharge at 25%
CHARGE_W = 250.0


def rover(env, start, charger, dump, latency, rng, totals):
    yield env.timeout(start)
    battery = BATTERY_WH

    def delay():
        return rng.expovariate(1 / latency) if latency > 0 else 0

    while True:
        # Recharge if low
        if battery <= BATTERY_WH * LOW_BATTERY:
            with charger.request(priority=battery) as req:
                yield req
                yield env.timeout((BATTERY_WH - battery) / CHARGE_W * 3600)
                battery = BATTERY_WH

        # Drive out
        t = rng.lognormvariate(np.log(90), 0.2)
        yield env.timeout(t)
        battery -= 0.03 * t

        # Wait for command
        d = delay()
        yield env.timeout(d)
        battery -= 0.005 * d

        # Dig
        t = rng.triangular(110, 190, 140)   # low, high, most likely
        yield env.timeout(t)
        battery -= 0.06 * t

        # Drive back
        t = rng.lognormvariate(np.log(95), 0.2)
        yield env.timeout(t)
        battery -= 0.035 * t

        # Wait for command, then queue to dump
        yield env.timeout(delay())
        with dump.request() as req:
            yield req
            t = rng.triangular(25, 50, 35)
            yield env.timeout(t)
            battery -= 0.015 * t

        totals["kg"] += LOAD_KG


def run_once(latency, seed):
    rng = random.Random(seed)
    env = simpy.Environment()
    charger = simpy.PriorityResource(env, capacity=1)
    dump = simpy.Resource(env, capacity=1)
    totals = {"kg": 0}
    for i in range(NUM_ROVERS):
        env.process(rover(env, i * 15, charger, dump, latency, rng, totals))
    env.run(until=SHIFT_S)
    return totals["kg"] / (SHIFT_S / 3600)


latencies = [0, 2, 5, 10, 15, 20, 30]
means, errors = [], []
for lat in latencies:
    results = [run_once(lat, 1000 + r) for r in range(25)]
    means.append(np.mean(results))
    errors.append(1.96 * np.std(results, ddof=1) / np.sqrt(len(results)))
    print(f"Latency {lat:2d}s: {means[-1]:.1f} kg/hr")

os.makedirs("plots", exist_ok=True)
plt.errorbar(latencies, means, yerr=errors, fmt="-o", capsize=5)
plt.title("3-Rover Throughput vs. Communication Delay")
plt.xlabel("Mean delay per command (s)")
plt.ylabel("Soil delivered (kg/hr)")
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/throughput_vs_latency.png", dpi=300)
print("Graph saved in the plots folder")
