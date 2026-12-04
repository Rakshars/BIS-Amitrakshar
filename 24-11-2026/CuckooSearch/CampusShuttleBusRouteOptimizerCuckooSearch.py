import random
import numpy as np

# Distance matrix between campus locations
distance = np.array([
    [0, 4, 7, 3, 8],
    [4, 0, 2, 6, 5],
    [7, 2, 0, 4, 3],
    [3, 6, 4, 0, 2],
    [8, 5, 3, 2, 0]
])

n = 5
nests = 10
max_iter = 100

# Calculate total route distance
def fitness(route):
    total = distance[0][route[0]]

    for i in range(len(route) - 1):
        total += distance[route[i]][route[i + 1]]

    total += distance[route[-1]][0]

    return total

# Initialize nests (random routes)
random.seed(42)

population = [
    random.sample(range(1, n), n - 1)
    for _ in range(nests)
]

fitness_values = [fitness(route) for route in population]

# Cuckoo Search
for iteration in range(max_iter):

    # Generate new solutions using random swaps
    for i in range(nests):

        new_route = population[i].copy()

        # Levy-flight-like random movement
        swaps = random.randint(1, 2)

        for _ in range(swaps):
            a, b = random.sample(range(len(new_route)), 2)

            new_route[a], new_route[b] = (
                new_route[b], new_route[a]
            )

        new_fitness = fitness(new_route)

        # Replace if better
        if new_fitness < fitness_values[i]:
            population[i] = new_route
            fitness_values[i] = new_fitness

    # Abandon worst nests
    worst = sorted(
        range(nests),
        key=lambda i: fitness_values[i],
        reverse=True
    )

    for i in worst[:2]:
        population[i] = random.sample(
            range(1, n), n - 1
        )

        fitness_values[i] = fitness(population[i])

# Find best route
best_index = fitness_values.index(min(fitness_values))

best_route = population[best_index]
best_distance = fitness_values[best_index]

locations = [
    "Campus Gate",
    "Library",
    "Hostel",
    "Canteen",
    "Academic Block"
]

print("Best Shuttle Bus Route:")

print("Campus Gate", end=" -> ")

for stop in best_route:
    print(locations[stop], end=" -> ")

print("Campus Gate")

print("Minimum Distance:", best_distance)