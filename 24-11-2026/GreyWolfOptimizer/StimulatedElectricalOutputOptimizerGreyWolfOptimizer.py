import numpy as np

# Electrical output function
def electrical_output(x):

    V, I, f = x

    output = V * I * np.exp(
        -0.0005 * (f - 50) ** 2
    )

    return output


# Grey Wolf Optimizer parameters
n_wolves = 20
dimensions = 3
max_iter = 100

lower = np.array([0, 0, 1])
upper = np.array([12, 2, 100])

# Initialize wolves
np.random.seed(7)

wolves = np.random.uniform(
    lower, upper, (n_wolves, dimensions)
)

# Grey Wolf Optimization
for iteration in range(max_iter):

    fitness = np.array([
        electrical_output(wolf)
        for wolf in wolves
    ])

    # Identify Alpha, Beta and Delta
    sorted_indices = np.argsort(fitness)[::-1]

    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    # Decrease parameter a from 2 to 0
    a = 2 - 2 * iteration / (max_iter - 1)

    new_wolves = []

    for wolf in wolves:

        positions = []

        for leader in [alpha, beta, delta]:

            r1 = np.random.random(dimensions)
            r2 = np.random.random(dimensions)

            A = 2 * a * r1 - a
            C = 2 * r2

            D = np.abs(C * leader - wolf)

            X = leader - A * D

            positions.append(X)

        # Update wolf position
        new_position = np.mean(positions, axis=0)

        new_wolves.append(new_position)

    # Keep values within limits
    wolves = np.clip(
        np.array(new_wolves),
        lower,
        upper
    )

# Find best electrical output
fitness = np.array([
    electrical_output(wolf)
    for wolf in wolves
])

best_index = np.argmax(fitness)

best_parameters = wolves[best_index]
best_output = fitness[best_index]

print("Optimal Voltage:", round(best_parameters[0], 2))
print("Optimal Current:", round(best_parameters[1], 2))
print("Optimal Frequency:", round(best_parameters[2], 2))
print("Maximum Electrical Output:", round(best_output, 2))