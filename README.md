# Easy21 Reinforcement Learning Implementation

This implementation solves the Easy21 assignment with:
1. Environment implementation
2. Monte Carlo Control
3. TD Learning (Sarsa(λ))
4. Linear Function Approximation

## Installation

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`

## Running the Experiments

Run the main script: `python run_experiments.py`

Results will be saved in the `easy21_results` directory.

## File Structure

- `easy21/environment.py`: Easy21 game environment
- `easy21/mc_control.py`: Monte Carlo control implementation
- `easy21/sarsa_lambda.py`: Sarsa(λ) implementation
- `easy21/linear_approx.py`: Linear function approximation implementation
- `easy21/utils.py`: Utility functions for plotting
- `run_experiments.py`: Main script to run all experiments
- `requirements.txt`: Python dependencies

## Results

The experiments will generate:
1. Optimal value function plot from Monte Carlo control
2. MSE vs λ plots for Sarsa(λ) and linear approximation
3. Learning curves for λ=0 and λ=1
4. Discussion of results in text format