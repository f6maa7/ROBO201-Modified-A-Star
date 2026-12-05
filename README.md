# ROBO201 – Modified A* for Indoor Navigation

## Project Overview
This project compares Standard A* and Modified A* for indoor robot navigation. Modified A* includes obstacle clearance and turning penalties.

## Software Requirements
- Python 3.15.2
- NumPy 2.5.5
- Matplotlib 3.11.2

## Installation
Install the required libraries:

`python -m pip install numpy==2.5.5 matplotlib==3.11.2`

## How to Run
Run the following command:

`python main.py`

Close the map window and enter the start and goal coordinates in meters. Close each plot to continue.

## Project Files
- main.py: Map generation, obstacle inflation, path planning and testing.
- ROBO201_results.csv: Performance comparison results.
- ROBO201_raw_timings.csv: Raw runtime measurements.

## Testing
Five fixed start and goal pairs were tested ten times per algorithm, resulting in 100 runs.

## Map Settings
- Map size: 8 m × 6 m
- Grid size: 60 × 80 cells
- Resolution: 0.10 m
- Robot radius: 0.15 m
- Safety margin: 0.05 m
- Obstacle inflation: 0.20 m
