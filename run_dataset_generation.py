"""
run_experiment.py

This script conducts experiments to enumerate a library of mathematical programs.
It supports two main modes of operation:
1. Enumeration without compositional alternatives.
2. Enumeration with compositional alternatives.

The script generates a set of test points, runs the enumeration algorithm under
specified constraints (e.g., max operations, timeout), and saves the resulting
program libraries to disk.
"""

import argparse
import logging
import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import qmc

# Assuming these are your custom modules
from src.abstraction_catalog import add_program_to_abstraction_library
from src.rmp_enumeration import run_minimum_library_enumeration
from src.tree import PRIMITIVE_LIBRARY

# --- Configuration ---

# Set up a logger for clear, timestamped output
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# Default parameters for the experiment. Can be overridden by command-line args.
class ExperimentConfig:
    """Groups all experiment parameters into a single configuration object."""
    MAX_NUM_INPUTS: int = 1
    MAX_NUM_OPS: int = 6
    NUM_TEST_POINTS: int = 10000
    TEST_POINTS_UPPER_BOUND: float = 10000.0 #10.0
    SEED: int = 42
    SAMPLING_POLICY: str = "exhaustive_enumeration"
    NUM_WORKERS: int = 48
    TIMEOUT: int = 600  # in seconds
    SAMPLING_BUDGET: int = 1000000000 # 1 billion samples max, -> set to very large number if you want exhaustive enumeration.
    PRIMITIVE_COLLECTION: List[str] = [
        "add V_0 V_1",
        "mult V_0 V_1",
        "negative V_0",
        "inv V_0",
        "log V_0",
        "exp V_0",
        "sin V_0",
        "cos V_0",
        "square V_0",
        "sqrt V_0",
    ]


# --- Helper Functions ---

def initialize_abstraction_library(
    primitive_collection: List[str],
) -> Dict[str, Any]:
    """
    Initializes the abstraction library with the provided primitive programs.

    Args:
        primitive_collection: A list of strings, each representing a primitive program.

    Returns:
        A dictionary representing the initialized abstraction library.
    """
    logger.info("Initializing abstraction library with primitives...")
    abstraction_library = {}
    for i, primitive_str in enumerate(primitive_collection):
        abstraction_library = add_program_to_abstraction_library(
            abstraction_library=abstraction_library,
            primitive_library=PRIMITIVE_LIBRARY,
            operator_arities=None,
            program_counter=i,
            program=primitive_str,
        )
    logger.info(f"Initialized library with {len(abstraction_library)} primitives.")
    return abstraction_library


def generate_test_points(
    num_inputs: int, num_points: int, upper_bound: float, seed: int
) -> np.ndarray:
    """
    Generates quasi-random test points using a Halton sequence.

    Args:
        num_inputs: The dimensionality of the test points (d).
        num_points: The number of points to generate (n).
        upper_bound: The absolute upper bound for the range [-bound, +bound].
        seed: The random seed for reproducibility.

    Returns:
        A numpy array of shape (num_points, num_inputs) with the test data.
    """
    logger.info(f"Generating {num_points} test points in {num_inputs}D space...")
    halton_sampler = qmc.Halton(d=num_inputs, seed=seed)
    # Scale points from [0, 1] to [-upper_bound, upper_bound]
    points = halton_sampler.random(n=num_points) * 2 * upper_bound - upper_bound
    return points


def run_single_experiment(
    config: ExperimentConfig,
    test_points: np.ndarray,
    base_abstraction_library: Dict,
    add_alternatives: bool,
    keep_unique_only: bool,
    output_dir: Path,
):
    """
    Runs a single enumeration experiment and saves the results.

    Args:
        config: The experiment configuration object.
        test_points: The numpy array of test points.
        base_abstraction_library: The initial library containing primitives.
        add_alternatives: A boolean flag to control the enumeration strategy.
        output_dir: The directory where results will be saved.
    """
    #exp_name = "with_alternatives" if add_alternatives else "no_alternatives"
    exp_name = "unique" if keep_unique_only else "all_executable"
    logger.info(f"--- Starting Experiment: {exp_name} ---")

    start_time = time.time()
    program_collection_dict = run_minimum_library_enumeration(
        X=test_points,
        max_num_inputs=config.MAX_NUM_INPUTS,
        max_num_ops=config.MAX_NUM_OPS,
        num_workers=config.NUM_WORKERS,
        add_alternatives=add_alternatives,
        timeout=config.TIMEOUT,
        abstraction_library=base_abstraction_library.copy(), # Use a copy to avoid side-effects
        primitive_library=PRIMITIVE_LIBRARY,
        sampling_policy=config.SAMPLING_POLICY,
        sampling_budget=config.SAMPLING_BUDGET,
        keep_unique_only=keep_unique_only,
    )
    duration = time.time() - start_time
    logger.info(f"Enumeration completed in {duration:.2f} seconds.")

    # Flatten the dictionary of {hash: [programs]} into a single list
    program_collection = [
        rmp for rmp_list in program_collection_dict.values() for rmp in rmp_list
    ]

    logger.info(f"Generated {len(program_collection)} programs for '{exp_name}'.")

    # Save results to a file
    output_path = output_dir / f"program_library_{exp_name}_{config.MAX_NUM_OPS}.pkl"
    try:
        with open(output_path, "wb") as f:
            pickle.dump(program_collection, f)
        logger.info(f"Results saved successfully to {output_path}")
    except IOError as e:
        logger.error(f"Failed to save results to {output_path}: {e}")


# --- Main Execution Block ---

def main(args):
    """
    Main function to set up and run the experiments.
    """
    # Create an immutable config object from args
    config = ExperimentConfig()
    config.MAX_NUM_OPS = args.max_ops
    config.TIMEOUT = args.timeout
    config.NUM_WORKERS = args.num_workers

    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting experiments with config: max_ops={config.MAX_NUM_OPS}, timeout={config.TIMEOUT}s")

    # --- Setup Phase (common to all experiments) ---
    
    # Turn off specific warnings (e.g., from sympy if it's noisy)
    # Be specific if possible, e.g., warnings.filterwarnings("ignore", category=YourWarningType)
    warnings.filterwarnings("ignore")

    # 1. Initialize the base library of primitives
    base_abstraction_library = initialize_abstraction_library(config.PRIMITIVE_COLLECTION)

    # 2. Generate test points
    test_points = generate_test_points(
        num_inputs=config.MAX_NUM_INPUTS,
        num_points=config.NUM_TEST_POINTS,
        upper_bound=config.TEST_POINTS_UPPER_BOUND,
        seed=config.SEED,
    )

    # Ensure test points are float32
    test_points = test_points.astype(np.float32)

    # --- Execution Phase ---

    # Experiment 1: Unique Enumeration without alternatives
    # run_single_experiment(
    #     config=config,
    #     test_points=test_points,
    #     base_abstraction_library=base_abstraction_library,
    #     add_alternatives=False,
    #     output_dir=output_dir,
    #     keep_unique_only=True,
    # )

    # Experiment 2: Unique Enumeration with alternatives
    # run_single_experiment(
    #     config=config,
    #     test_points=test_points,
    #     base_abstraction_library=base_abstraction_library,
    #     add_alternatives=True,
    #     output_dir=output_dir,
    #     keep_unique_only=True,
    # )

    # Experiment 3: All Executable Enumeration without alternatives
    run_single_experiment(
        config=config,
        test_points=test_points,
        base_abstraction_library=base_abstraction_library,
        add_alternatives=True, 
        output_dir=output_dir,
        keep_unique_only=False, 
    )

    logger.info("All experiments completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run program enumeration experiments."
    )
    parser.add_argument(
        "--max-ops",
        type=int,
        default=ExperimentConfig.MAX_NUM_OPS,
        help=f"Maximum number of operations in a program (default: {ExperimentConfig.MAX_NUM_OPS})."
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=ExperimentConfig.TIMEOUT,
        help=f"Timeout in seconds for the enumeration process (default: {ExperimentConfig.TIMEOUT})."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=ExperimentConfig.NUM_WORKERS,
        help=f"Number of parallel workers to use (default: {ExperimentConfig.NUM_WORKERS})."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./datasets",
        help="Directory to save the experiment results (default: 'datasets')."
    )

    args = parser.parse_args()
    main(args)