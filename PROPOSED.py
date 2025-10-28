import time
import numpy as np

def PROPOSED(population,objective_function,  lower_bounds, upper_bounds,  max_iterations):
    # Objective function: Function to be optimized
    # Bounds: Bounds of the search space (e.g., [(lower_bound_1, upper_bound_1), (lower_bound_2, upper_bound_2), ...])
    # Population size: Number of gannets in each iteration
    # Max iterations: Maximum number of iterations
    population_size,dimension = population.shape[0],population.shape[1]
    fitness = np.zeros(population_size)
    Convergence =  np.zeros(max_iterations)
    ct = time.time()
    # Step 2: Main loop
    for iteration in range(max_iterations):
        # Step 3: Evaluation
        for i in range(population_size):
            fitness[i] = objective_function(population[i])
        # Step 4: Sort the population based on fitness
        sorted_indices = np.argsort(fitness)
        bestfit = min(fitness)
        worstfit = max(fitness)
        rand = bestfit / ((bestfit / worstfit) / (worstfit / bestfit))
        population = population[sorted_indices]
        fitness = fitness[sorted_indices]
        # Step 5: Update the population
        new_population = np.zeros((population_size, dimension))
        for i in range(population_size):
            c = np.random.randint(population_size)
            d = np.random.randint(population_size)
            while c == d:
                d = np.random.randint(population_size)
            for j in range(dimension):
                new_population[i, j] = population[i, j] + rand * (population[c, j] - population[d, j])
                new_population[i, j] = np.clip(new_population[i, j], lower_bounds[j], upper_bounds[j])
        population = new_population
        Convergence[iteration] = fitness
    # Step 6: Return the best solution
    best_index = np.argmin(fitness)
    best_solution = population[best_index]
    best_fitness = fitness[best_index]
    ct = time.time()-ct
    return best_solution, best_fitness,Convergence, ct
