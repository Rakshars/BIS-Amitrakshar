import numpy as np
import multiprocessing as mp
import time

def update_chunk(args):
    chunk_with_halo, start_row, end_row = args
    height, width = chunk_with_halo.shape

    current = chunk_with_halo.copy()
    next_state = np.zeros((end_row - start_row, width - 2), dtype=np.uint8)

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            neighbors_sum = (
                current[i-1, j-1] + current[i-1, j] + current[i-1, j+1] +
                current[i,   j-1]                   + current[i,   j+1] +
                current[i+1, j-1] + current[i+1, j] + current[i+1, j+1]
            )

            if current[i, j] == 1:
                if neighbors_sum < 2 or neighbors_sum > 3:
                    next_state[i-1, j-1] = 0
                else:
                    next_state[i-1, j-1] = 1
            else:
                if neighbors_sum == 3:
                    next_state[i-1, j-1] = 1
                else:
                    next_state[i-1, j-1] = 0

    return next_state, start_row, end_row

def run_parallel_cellular_automaton(grid, steps=5, num_processes=None):
    if num_processes is None:
        num_processes = mp.cpu_count()

    height, width = grid.shape
    chunk_size = height // num_processes

    print(f"Processing a {height}x{width} grid with {num_processes} parallel processes...")

    for step in range(steps):
        t0 = time.time()
        tasks = []

        for p in range(num_processes):
            start_row = p * chunk_size
            end_row = height if p == num_processes - 1 else (p + 1) * chunk_size

            pad_top = 1
            pad_bottom = 1

            top_idx = (start_row - pad_top) % height
            bottom_idx = (end_row + pad_bottom) % height

            if start_row < end_row:
                if top_idx > start_row:
                    chunk_rows = np.vstack([grid[-1:], grid[start_row:end_row]])
                else:
                    chunk_rows = grid[start_row - 1:end_row]

                if bottom_idx <= end_row:
                    chunk_rows = np.vstack([chunk_rows, grid[:1]])
                else:
                    chunk_rows = np.vstack([chunk_rows, grid[end_row:end_row + 1]])

                left_col = chunk_rows[:, -1:]
                right_col = chunk_rows[:, :1]
                chunk_with_halo = np.hstack([left_col, chunk_rows, right_col])

                tasks.append((chunk_with_halo, start_row, end_row))

        with mp.Pool(processes=num_processes) as pool:
            results = pool.map(update_chunk, tasks)

        new_grid = np.zeros_like(grid)
        for next_state, start, end in results:
            new_grid[start:end, :] = next_state

        grid = new_grid
        print(f"Step {step + 1}/{steps} completed in {time.time() - t0:.4f} seconds.")

    return grid

if __name__ == "__main__":
    grid_size = 2000
    large_dataset_grid = np.random.randint(2, size=(grid_size, grid_size), dtype=np.uint8)

    # Analyze initial state
    initial_active = np.sum(large_dataset_grid)
    initial_percentage = (initial_active / large_dataset_grid.size) * 100
    print("--- Initial Grid Metrics ---")
    print(f"Total Grid Cells: {large_dataset_grid.size}")
    print(f"Active (1) Cells: {initial_active} ({initial_percentage:.2f}%)")
    print("----------------------------\n")

    # Run simulation
    final_grid = run_parallel_cellular_automaton(large_dataset_grid, steps=5)

    # Analyze final state ("best / final values")
    final_active = np.sum(final_grid)
    final_percentage = (final_active / final_grid.size) * 100
    print("\n--- Final Grid Metrics (Best / Output Values) ---")
    print(f"Final Active (1) Cells: {final_active} ({final_percentage:.2f}%)")
    print("-----------------------------------------------")