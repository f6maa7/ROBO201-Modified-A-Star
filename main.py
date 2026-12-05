
import numpy as np
import matplotlib.pyplot as plt
import heapq

import time
import statistics
import csv


# MAP SETTINGS


ROWS = 60
COLS = 80

# Each grid cell represents 0.10 meters
RESOLUTION = 0.10

# Robot radius + safety margin
ROBOT_RADIUS = 0.15
SAFETY_MARGIN = 0.05

# Total obstacle inflation distance
INFLATION_DISTANCE = ROBOT_RADIUS + SAFETY_MARGIN

# Create an empty map

grid = np.zeros((ROWS, COLS), dtype=int)


# CREATE THE BUILDING WALLS

# Outer walls
grid[0, :] = 1
grid[-1, :] = 1
grid[:, 0] = 1
grid[:, -1] = 1

# Wall separating the left room and corridor
# Leave a doorway between rows 25 and 30
grid[1:25, 25] = 1
grid[31:59, 25] = 1

# Horizontal wall in the right section
# Leave a doorway between columns 48 and 53
grid[30, 26:48] = 1
grid[30, 54:79] = 1

# Wall separating two rooms on the right
# Leave a doorway between rows 17 and 22
grid[1:17, 55] = 1
grid[23:30, 55] = 1



# ADD FURNITURE


# Furniture in the left room
grid[10:17, 8:16] = 1
grid[39:44, 8:16] = 1

# Furniture in the upper right room
grid[8:13, 64:70] = 1

# Furniture in the lower right room
grid[39:45, 62:70] = 1

# Small obstacle in the corridor area
grid[38:42, 37:41] = 1



# INFLATE OBSTACLES


def inflate_obstacles(original_grid, distance):

    inflated_grid = original_grid.copy()

    # Number of cells needed for inflation
    cells = int(np.ceil(distance / RESOLUTION))

    # Unknown cells must also be treated as blocked
    blocked = (original_grid != 0)

    # Check every blocked cell
    for row in range(ROWS):
        for col in range(COLS):

            if blocked[row, col]:

                # Check nearby cells
                for dr in range(-cells, cells + 1):
                    for dc in range(-cells, cells + 1):

                        # Keep inflation circular
                        actual_distance = np.sqrt(dr**2 + dc**2)

                        if actual_distance * RESOLUTION <= distance:

                            new_row = row + dr
                            new_col = col + dc

                            # Check map boundaries
                            if (0 <= new_row < ROWS and
                                0 <= new_col < COLS):

                                inflated_grid[new_row, new_col] = 1

    return inflated_grid


# Create inflated map
inflated_grid = inflate_obstacles(
    grid, INFLATION_DISTANCE
)


# DISPLAY BOTH MAPS

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

# Original map
axes[0].imshow(grid, cmap="Greys", origin="upper")
axes[0].set_title("Original Indoor Map")

# Inflated map
axes[1].imshow(inflated_grid, cmap="Greys", origin="upper")
axes[1].set_title("Map After Obstacle Inflation")

for ax in axes:
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")
    ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.show()



# 6. STANDARD A* ALGORITHM


# Calculate the octile distance heuristic
def heuristic(current, goal):

    dr = abs(current[0] - goal[0])
    dc = abs(current[1] - goal[1])

    return RESOLUTION * (
        max(dr, dc) +
        (np.sqrt(2) - 1) * min(dr, dc)
    )


# Check whether a cell is safe to visit
def is_valid_cell(row, col):

    if row < 0 or row >= ROWS:
        return False

    if col < 0 or col >= COLS:
        return False

    if inflated_grid[row, col] != 0:
        return False

    return True


# Standard A* search
def a_star(start, goal):

    # Possible movements: 8 directions
    directions = [
        (-1, 0), (1, 0),
        (0, -1), (0, 1),
        (-1, -1), (-1, 1),
        (1, -1), (1, 1)
    ]

    # Priority queue
    open_list = []

    # Store the cost of reaching each cell
    g_score = {start: 0}

    # Store the previous cell
    parents = {}

    # Store explored cells
    explored = []

    # Add starting cell
    start_h = heuristic(start, goal)

    heapq.heappush(
        open_list,
        (start_h, start_h, start[0], start[1])
    )

    while open_list:

        f, h, row, col = heapq.heappop(open_list)

        current = (row, col)

        # Ignore old queue entries
        if f > g_score[current] + heuristic(current, goal) + 1e-9:
            continue

        explored.append(current)

        # Check if goal is reached
        if current == goal:

            path = [goal]

            while path[-1] != start:
                path.append(parents[path[-1]])

            path.reverse()

            path_length = g_score[goal]

            return path, explored, path_length

        # Check neighboring cells
        for dr, dc in directions:

            new_row = row + dr
            new_col = col + dc

            neighbor = (new_row, new_col)

            # Check if the cell is free
            if not is_valid_cell(new_row, new_col):
                continue

            # Prevent diagonal corner cutting
            if dr != 0 and dc != 0:

                if not is_valid_cell(row + dr, col):
                    continue

                if not is_valid_cell(row, col + dc):
                    continue

            # Calculate movement distance
            if dr != 0 and dc != 0:
                move_cost = RESOLUTION * np.sqrt(2)
            else:
                move_cost = RESOLUTION

            # Calculate new travel cost
            new_g = g_score[current] + move_cost

            if new_g < g_score.get(neighbor, float("inf")):

                g_score[neighbor] = new_g
                parents[neighbor] = current

                new_h = heuristic(neighbor, goal)
                new_f = new_g + new_h

                heapq.heappush(
                    open_list,
                    (new_f, new_h, new_row, new_col)
                )

    return None, explored, None



# 7. ENTER START AND GOAL

print("\nSTANDARD A* PATH PLANNING")

print("Enter coordinates in meters.")
print("Origin: top-left corner of the map.")
print("X increases to the right; Y increases downward.")

while True:

    start_x = float(input("Enter start X (meters): "))
    start_y = float(input("Enter start Y (meters): "))

    goal_x = float(input("Enter goal X (meters): "))
    goal_y = float(input("Enter goal Y (meters): "))

    # Convert meters into grid cells
    start = (
        int(start_y / RESOLUTION),
        int(start_x / RESOLUTION)
    )

    goal = (
        int(goal_y / RESOLUTION),
        int(goal_x / RESOLUTION)
    )

    if not is_valid_cell(*start):
        print("Start position is blocked or outside the map. Try again.")
        continue

    if not is_valid_cell(*goal):
        print("Goal position is blocked or outside the map. Try again.")
        continue

    break



# 8. RUN STANDARD A*

path, explored, path_length = a_star(start, goal)

if path is None:

    print("No path found.")

else:

    print("Path found!")
    print("Path length:", round(path_length, 3), "meters")
    print("Expanded cells:", len(explored))

    # Display the result
    plt.figure(figsize=(10, 7))

    plt.imshow(inflated_grid, cmap="Greys", origin="upper")

    # Display explored cells
    if explored:
        explored_rows = [cell[0] for cell in explored]
        explored_cols = [cell[1] for cell in explored]

        plt.scatter(
            explored_cols,
            explored_rows,
            color="lightblue",
            s=8,
            label="Explored Cells"
        )

    # Display final path
    path_rows = [cell[0] for cell in path]
    path_cols = [cell[1] for cell in path]

    plt.plot(
        path_cols,
        path_rows,
        color="red",
        linewidth=2,
        label="A* Path"
    )

    # Display start and goal
    plt.scatter(start[1], start[0], color="green",
                s=80, label="Start")

    plt.scatter(goal[1], goal[0], color="blue",
                s=80, label="Goal")

    plt.title("Standard A* Path Planning")
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()



# 9. MODIFIED A* SETTINGS

CLEARANCE_LIMIT = 0.50
CLEARANCE_WEIGHT = 2.0

# Additional cost for each 45-degree turn
TURN_WEIGHT = 0.05

# Eight possible movement directions
DIRECTIONS = [
    (-1, 0), (-1, 1),
    (0, 1), (1, 1),
    (1, 0), (1, -1),
    (0, -1), (-1, -1)
]



# 10. CALCULATE OBSTACLE CLEARANCE


def calculate_clearance():

    # Find all blocked cells in the inflated map
    blocked_cells = np.argwhere(inflated_grid != 0)

    # Store the clearance of each cell in meters
    clearance_map = np.zeros((ROWS, COLS))

    for row in range(ROWS):
        for col in range(COLS):

            if not is_valid_cell(row, col):
                continue

            # Distance to every blocked cell
            differences = blocked_cells - np.array([row, col])

            distances = np.sqrt(
                differences[:, 0] ** 2 +
                differences[:, 1] ** 2
            )

            # Nearest obstacle distance in meters
            clearance_map[row, col] = (
                np.min(distances) * RESOLUTION
            )

    return clearance_map


# Calculate clearance once, before searching
clearance_map = calculate_clearance()



# 11. OBSTACLE-CLEARANCE PENALTY


def clearance_penalty(row, col):

    clearance = clearance_map[row, col]

    penalty = max(
        0.0,
        1.0 - clearance / CLEARANCE_LIMIT
    )

    return penalty



# 12. TURNING PENALTY


def turning_penalty(previous_direction, new_direction):

    # No turning penalty for the first move
    if previous_direction == -1:
        return 0.0

    # Difference between the two directions
    difference = abs(new_direction - previous_direction)

    # Use the smaller rotation angle
    turns = min(difference, 8 - difference)

    return TURN_WEIGHT * turns


# 13. MODIFIED A* ALGORITHM

def modified_a_star(start, goal):

    # State: (row, column, arrival_direction)
    # -1 means the robot has no previous direction
    start_state = (start[0], start[1], -1)

    open_list = []

    g_score = {start_state: 0.0}
    parents = {}

    explored = []
    expanded_states = set()

    start_h = heuristic(start, goal)

    # Fixed ordering makes the search deterministic
    counter = 0

    heapq.heappush(
        open_list,
        (start_h, start_h, counter, 0.0, start_state)
    )

    while open_list:

        f, h, _, queued_g, current = heapq.heappop(open_list)

        # Ignore outdated queue entries
        if queued_g > g_score.get(current, float("inf")) + 1e-9:
            continue

        if current in expanded_states:
            continue

        expanded_states.add(current)

        row, col, previous_direction = current

        explored.append((row, col))

        # Goal reached
        if (row, col) == goal:

            path = [(row, col)]
            state = current

            while state != start_state:
                state = parents[state]
                path.append((state[0], state[1]))

            path.reverse()

            return path, explored, g_score[current]

        # Check all eight directions
        for direction_index, (dr, dc) in enumerate(DIRECTIONS):

            new_row = row + dr
            new_col = col + dc

            if not is_valid_cell(new_row, new_col):
                continue

            # Prevent diagonal corner cutting
            if dr != 0 and dc != 0:

                if not is_valid_cell(row + dr, col):
                    continue

                if not is_valid_cell(row, col + dc):
                    continue

            # Calculate movement distance
            if dr != 0 and dc != 0:
                distance = RESOLUTION * np.sqrt(2)
            else:
                distance = RESOLUTION

            # Clearance-weighted movement cost
            penalty = clearance_penalty(new_row, new_col)

            movement_cost = distance * (
                1 + CLEARANCE_WEIGHT * penalty
            )

            # Add cost for changing direction
            turn_cost = turning_penalty(
                previous_direction,
                direction_index
            )

            total_move_cost = movement_cost + turn_cost

            new_g = g_score[current] + total_move_cost

            # Different arrival directions are separate states
            neighbor_state = (
                new_row,
                new_col,
                direction_index
            )

            if new_g + 1e-9 < g_score.get(
                neighbor_state, float("inf")
            ):

                g_score[neighbor_state] = new_g
                parents[neighbor_state] = current

                new_h = heuristic(
                    (new_row, new_col),
                    goal
                )

                new_f = new_g + new_h

                counter += 1

                heapq.heappush(
                    open_list,
                    (
                        new_f,
                        new_h,
                        counter,
                        new_g,
                        neighbor_state
                    )
                )

    return None, explored, None


# 14. RUN MODIFIED A*

print("\nMODIFIED A* PATH PLANNING")

modified_path, modified_explored, modified_cost = (
    modified_a_star(start, goal)
)

if modified_path is None:

    print("No path found using Modified A*.")

else:

    print("Modified A* path found!")

    # Calculate physical path length
    modified_length = 0.0

    for i in range(1, len(modified_path)):

        previous = modified_path[i - 1]
        current = modified_path[i]

        dr = current[0] - previous[0]
        dc = current[1] - previous[1]

        modified_length += (
            np.sqrt(dr ** 2 + dc ** 2) * RESOLUTION
        )

    print(
        "Path length:",
        round(modified_length, 3),
        "meters"
    )

    print(
        "Total modified cost:",
        round(modified_cost, 3)
    )

    print(
        "Expanded states:",
        len(modified_explored)
    )

    print(
        "Unique expanded cells:",
        len(set(modified_explored))
    )


# 15. COMPARE BOTH ALGORITHMS

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

results = [
    ("Standard A*", path, explored),
    ("Modified A*", modified_path, modified_explored)
]

for ax, (title, current_path, current_explored) in zip(
    axes, results
):

    ax.imshow(
        inflated_grid,
        cmap="Greys",
        origin="upper"
    )

    # Explored cells
    if current_explored:

        explored_rows = [
            cell[0] for cell in current_explored
        ]

        explored_cols = [
            cell[1] for cell in current_explored
        ]

        ax.scatter(
            explored_cols,
            explored_rows,
            color="lightblue",
            s=8,
            label="Explored Cells"
        )

    # Final path
    if current_path:

        path_rows = [
            cell[0] for cell in current_path
        ]

        path_cols = [
            cell[1] for cell in current_path
        ]

        ax.plot(
            path_cols,
            path_rows,
            color="red",
            linewidth=2,
            label="Planned Path"
        )

    # Starting point
    ax.scatter(
        start[1], start[0],
        color="green",
        s=80,
        label="Start"
    )

    # Goal point
    ax.scatter(
        goal[1], goal[0],
        color="blue",
        s=80,
        label="Goal"
    )

    ax.set_title(title)
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")
    ax.legend()
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()



# 16. AUTOMATIC PERFORMANCE TESTING


# Five fixed test cases.
# Coordinates are (row, column), not meters.
TEST_CASES = [
    ("Long route through doorways", (20, 20), (50, 70)),
    ("Inside left room", (20, 18), (50, 18)),
    ("Upper to lower middle", (10, 35), (45, 45)),
    ("Upper right to lower right", (20, 68), (50, 65)),
    ("Lower middle to upper right", (40, 30), (20, 68))
]

REPEATS = 10



# 17. PATH METRICS


def calculate_path_length(path):

    if path is None:
        return None

    total = 0.0

    for i in range(1, len(path)):
        row1, col1 = path[i - 1]
        row2, col2 = path[i]

        distance = np.sqrt(
            (row2 - row1) ** 2 +
            (col2 - col1) ** 2
        )

        total += distance * RESOLUTION

    return total


def calculate_path_clearance(path):

    if not path:
        return None, None

    values = [
        clearance_map[row, col]
        for row, col in path
    ]

    minimum = min(values)
    mean = statistics.mean(values)

    return minimum, mean


def calculate_weighted_cost(path):

    if path is None:
        return None

    total = 0.0

    for i in range(1, len(path)):

        row1, col1 = path[i - 1]
        row2, col2 = path[i]

        distance = RESOLUTION * np.sqrt(
            (row2 - row1) ** 2 +
            (col2 - col1) ** 2
        )

        penalty = clearance_penalty(row2, col2)

        total += distance * (
            1 + CLEARANCE_WEIGHT * penalty
        )

    return total



# 18. MEASURE PREPROCESSING TIME


# This is measured separately from A* search time.
preprocessing_start = time.perf_counter()

test_inflated_grid = inflate_obstacles(
    grid, INFLATION_DISTANCE
)

# calculate_clearance uses the existing inflated_grid,
# which is the same map used by both algorithms.
test_clearance_map = calculate_clearance()

preprocessing_time = (
    time.perf_counter() - preprocessing_start
)

# Verify that the recreated map matches the original.
assert np.array_equal(
    test_inflated_grid, inflated_grid
)

assert np.allclose(
    test_clearance_map, clearance_map
)

print("\nMAP PREPROCESSING")
print(
    "Preprocessing time:",
    round(preprocessing_time * 1000, 3),
    "ms"
)



# 19. RUN EACH PLANNER TEN TIMES


def test_planner(planner, start, goal):

    runtimes = []

    first_path = None
    first_explored = None

    for repeat in range(REPEATS):

        # Every call creates a fresh A* search.
        start_time = time.perf_counter()

        path, explored, cost = planner(start, goal)

        elapsed = (
            time.perf_counter() - start_time
        )

        runtimes.append(elapsed * 1000)
        raw_timing_results.append({
            "Planner": planner.__name__,
            "Start": str(start),
            "Goal": str(goal),
            "Run": repeat + 1,
            "Runtime (ms)": elapsed * 1000
})

        # Keep the first result for metrics.
        if repeat == 0:
            first_path = path
            first_explored = explored

        # Confirm deterministic search results.
        elif path != first_path:
            raise RuntimeError(
                "Planner returned different paths "
                "for the same start and goal."
            )

    median_runtime = statistics.median(runtimes)

    if first_path is None:

        return {
            "Status": "No path",
            "Path Length (m)": None,
            "Minimum Clearance (m)": None,
            "Mean Clearance (m)": None,
            "Expanded Cells": len(set(first_explored)),
            "Median Runtime (ms)": median_runtime,
            "Weighted Cost": None
        }

    minimum, mean = calculate_path_clearance(first_path)

    return {
        "Status": "Success",
        "Path Length (m)": calculate_path_length(first_path),
        "Minimum Clearance (m)": minimum,
        "Mean Clearance (m)": mean,
        "Expanded Cells": len(set(first_explored)),
        "Median Runtime (ms)": median_runtime,
        "Weighted Cost": calculate_weighted_cost(first_path)
    }



# 20. RUN ALL FIVE TEST CASES


results = []
raw_timing_results = []

for number, (name, start, goal) in enumerate(
    TEST_CASES, start=1
):

    print("\n" + "=" * 55)
    print("TEST CASE", number, "-", name)
    print("Start:", start, "Goal:", goal)

    # Check that both points are valid.
    if not is_valid_cell(*start):
        raise ValueError(
            f"Test {number}: blocked start {start}"
        )

    if not is_valid_cell(*goal):
        raise ValueError(
            f"Test {number}: blocked goal {goal}"
        )

    planners = [
        ("Standard A*", a_star),
        ("Modified A*", modified_a_star)
    ]

    for planner_name, planner_function in planners:

        metrics = test_planner(
            planner_function, start, goal
        )

        row = {
            "Test": number,
            "Test Name": name,
            "Planner": planner_name,
            "Start": str(start),
            "Goal": str(goal)
        }

        row.update(metrics)
        results.append(row)

        print("\n", planner_name)

        for metric, value in metrics.items():

            if isinstance(value, float):
                value = round(value, 4)

            print(metric + ":", value)



# 21. SAVE RESULTS AS CSV


filename = "ROBO201_results.csv"

with open( 
    filename,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()

    for result in results:

        rounded_result = {}

        for key, value in result.items():

            if isinstance(value, float):
                rounded_result[key] = round(value, 5)
            else:
                rounded_result[key] = value

        writer.writerow(rounded_result)


# 22. PRINT RESULTS TABLE


print("\n" + "=" * 95)
print("FINAL PERFORMANCE COMPARISON")
print("=" * 95)

print(
    f"{'Test':<6}"
    f"{'Planner':<15}"
    f"{'Length(m)':<13}"
    f"{'MinClr(m)':<13}"
    f"{'MeanClr(m)':<13}"
    f"{'Cells':<10}"
    f"{'Time(ms)':<12}"
    f"{'Weighted':<12}"
)

for result in results:

    def display_number(value):
        if value is None:
            return "N/A"
        return f"{value:.3f}"

    print(
        f"{result['Test']:<6}"
        f"{result['Planner']:<15}"
        f"{display_number(result['Path Length (m)']):<13}"
        f"{display_number(result['Minimum Clearance (m)']):<13}"
        f"{display_number(result['Mean Clearance (m)']):<13}"
        f"{result['Expanded Cells']:<10}"
        f"{display_number(result['Median Runtime (ms)']):<12}"
        f"{display_number(result['Weighted Cost']):<12}"
    )

print("\nPreprocessing time (ms):",
      round(preprocessing_time * 1000, 3))

print("\nResults saved to:", filename)
print("Automatic testing completed!")


with open("ROBO201_raw_timings.csv", "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Planner", "Start", "Goal",
            "Run", "Runtime (ms)"
        ]
    )

    writer.writeheader()
    writer.writerows(raw_timing_results)

print("Raw timing results saved!")

