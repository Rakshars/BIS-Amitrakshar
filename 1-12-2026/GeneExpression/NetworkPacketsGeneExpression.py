import numpy as np

NUM_PACKETS = 50
MAX_BANDWIDTH = 250

np.random.seed(42)

packet_sizes = np.random.randint(10, 50, size=NUM_PACKETS)
packet_priorities = np.random.randint(1, 10, size=NUM_PACKETS)

POP_SIZE = 100
GENERATIONS = 100
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.8
ELITE_SIZE = 2

def fitness_function(chromosome):
    total_size = np.sum(chromosome * packet_sizes)
    total_priority = np.sum(chromosome * packet_priorities)
    if total_size > MAX_BANDWIDTH:
        return 0
    return total_priority

def repair_chromosome(chromosome):
    chromosome = chromosome.copy()
    while np.sum(chromosome * packet_sizes) > MAX_BANDWIDTH:
        selected_indices = np.where(chromosome == 1)[0]
        if len(selected_indices) == 0:
            break
        ratios = packet_priorities[selected_indices] / packet_sizes[selected_indices]
        worst_index = selected_indices[np.argmin(ratios)]
        chromosome[worst_index] = 0
    return chromosome

def initialize_population(pop_size, num_packets):
    population = np.random.randint(2, size=(pop_size, num_packets))
    for i in range(pop_size):
        population[i] = repair_chromosome(population[i])
    return population

def selection(population, fitnesses):
    total_fitness = np.sum(fitnesses)
    if total_fitness == 0:
        probabilities = np.ones(len(fitnesses)) / len(fitnesses)
    else:
        probabilities = fitnesses / total_fitness
    selected_indices = np.random.choice(len(population), size=len(population), p=probabilities)
    return population[selected_indices]

def crossover(parent1, parent2):
    if np.random.rand() < CROSSOVER_RATE:
        point = np.random.randint(1, NUM_PACKETS - 1)
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2
    return parent1.copy(), parent2.copy()

def mutate(chromosome):
    chromosome = chromosome.copy()
    for idx in range(len(chromosome)):
        if np.random.rand() < MUTATION_RATE:
            chromosome[idx] = 1 - chromosome[idx]
    return chromosome

def run_genetic_algorithm():
    population = initialize_population(POP_SIZE, NUM_PACKETS)
    best_fitness_history = []
    best_chromosome = None
    best_fitness = -1

    for generation in range(GENERATIONS):
        fitnesses = np.array([fitness_function(ind) for ind in population])
        gen_best_idx = np.argmax(fitnesses)

        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_chromosome = population[gen_best_idx].copy()

        best_fitness_history.append(best_fitness)
        selected_pop = selection(population, fitnesses)

        elite_indices = np.argsort(fitnesses)[-ELITE_SIZE:]
        next_population = [population[i].copy() for i in elite_indices]

        while len(next_population) < POP_SIZE:
            idx1, idx2 = np.random.choice(len(selected_pop), size=2, replace=False)
            parent1 = selected_pop[idx1]
            parent2 = selected_pop[idx2]

            child1, child2 = crossover(parent1, parent2)
            child1 = repair_chromosome(mutate(child1))
            child2 = repair_chromosome(mutate(child2))

            next_population.append(child1)
            if len(next_population) < POP_SIZE:
                next_population.append(child2)

        population = np.array(next_population)

    return best_chromosome, best_fitness, best_fitness_history

if __name__ == "__main__":
    best_sol, best_val, history = run_genetic_algorithm()
    selected_indices = np.where(best_sol == 1)[0]
    total_size = np.sum(best_sol * packet_sizes)
    total_priority = np.sum(best_sol * packet_priorities)
    average_priority = np.mean(packet_priorities[selected_indices]) if len(selected_indices) > 0 else 0

    print("\n--- Network Packet GA Optimization Results ---")
    print(f"Best Selection Priority Score: {best_val}")
    print(f"Total Bandwidth Used: {total_size} / {MAX_BANDWIDTH}")
    print(f"Remaining Bandwidth: {MAX_BANDWIDTH - total_size}")
    print(f"Packets Selected: {len(selected_indices)} out of {NUM_PACKETS}")
    print(f"Selected Packet Indices: {selected_indices.tolist()}")
    print(f"Total Priority: {total_priority}")
    print(f"Average Priority: {average_priority:.2f}")
    print(f"Bandwidth Constraint Satisfied: {total_size <= MAX_BANDWIDTH}")
    print("----------------------------------------------")
    print("\nFitness History:")
    print(history)
