import os
import sys
import json
import pickle
import logging
import argparse
import pandas as pd
import numpy as np
import torch
import math
from tqdm import tqdm
from pathlib import Path
from contextlib import nullcontext

# Internal imports
from src.models.modeling_language_model import Transformer, ModelArgs
from src.models.modeling_point_encoder import PointEncoder, PEModelArgs
from src.tokenizer import TreeTokenizer
from src.expression_library import library
from src.rmp_enumeration import prefix_to_numpy_str
from src.utils import load_program_library, init_library
from src.dataset import PointProgramDataset

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
def parse_args(args_list=None):
    parser = argparse.ArgumentParser(description="Evaluate Trained Model on Multiple Test Sets")
    
    # Model Identification
    parser.add_argument("--exp_name", type=str, required=True, help="The experiment name used for training (e.g. 'exp1_train_natural')")
    parser.add_argument("--seed", type=int, default=42, help="The seed used for training")
    
    # Paths
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints", help="Root dir of checkpoints")
    parser.add_argument("--dataset_dir", type=str, default="./datasets", help="Root dataset dir")
    
    # Evaluation Config
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Max tokens to generate")
    parser.add_argument("--samples_per_problem", type=int, default=64, help="Total samples (n) to generate per problem to estimate pass@k")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--abs_tol", type=float, default=1e-5, help="Absolute tolerance for correctness") # 1e-12, 1e-8, 1e-5 (float64 unit test precision, scientific computing precision, GPU float32 precision) -> we have to use gpu precision here, as our data comes from gpu and then is converted to .cpu()
    parser.add_argument("--rel_tol", type=float, default=1e-4, help="Relative tolerance for correctness") # 1e-9, 1e-5, 1e-4 (float64 unit test precision, scientific computing precision, GPU float32 precision)

    # Experimental Setups
    parser.add_argument("--test_sets", type=str, nargs="+", required=True, help="The test sets to evaluate on")
    parser.add_argument("--max_seq_len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--max_num_points", type=int, default=255, help="Max number of points")
    parser.add_argument("--num_runs", type=int, default=5, help="Number of times to repeat evaluation to compute mean and std")
    
    return parser.parse_args(args_list)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def estimate_pass_at_k(n, c, k):
    """
    Estimates pass@k using the unbiased estimator.
    n: total samples generated
    c: number of correct samples
    k: k-shot budget
    Formula: 1 - comb(n-c, k) / comb(n, k)
    """
    if n < k:
        return 0.0
        
    # If we have enough correct samples that we can't fail, return 1
    if n - c < k:
        return 1.0

    # Calculate combinations using log-sum-exp trick or math.comb for stability
    # 1 - ( (n-c) choose k ) / ( n choose k )
    
    prob_fail = math.comb(n - c, k) / math.comb(n, k)
    return 1.0 - prob_fail

def get_next_pending_experiment(experiment_spec):
    """
    Returns the first (exp_id, exp_params) where evaluation_done == False.
    If all experiments are completed, returns (None, None).
    """
    for exp_id, exp_list in experiment_spec.items():
        for exp_params in exp_list:
            if not exp_params.get("evaluation_done", True):
                return exp_id, exp_params
    return None, None

def load_checkpoint(run_dir, device):
    ckpt_path = os.path.join(run_dir, "best_ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        
    logging.info(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Load LM
    lm_args = ModelArgs(**checkpoint["lm_model_args"])
    lm_model = Transformer(lm_args).to(device)
    
    state_dict = checkpoint["lm_model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    lm_model.load_state_dict(state_dict)

    # Load PE
    pe_args = PEModelArgs(**checkpoint["pe_model_args"])
    pe_model = PointEncoder(pe_args).to(device)
    state_dict = checkpoint["pe_model"]
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    pe_model.load_state_dict(state_dict)

    lm_model.eval()
    pe_model.eval()
    return lm_model, pe_model

def safe_evaluate_program(program_str, x_input):
    try:
        program_list = program_str.split(" ")
        np_expr = prefix_to_numpy_str(program_list)
        lambda_func = eval(f"lambda x_0: {np_expr}", {'np': np})
        
        with np.errstate(all='ignore'):
            y_pred = lambda_func(x_input)
            
        if not np.all(np.isfinite(y_pred)):
            return None
        return y_pred  
    except Exception:
        return None

def is_correct_match(y_true, y_pred, abs_tol=1e-8, rel_tol=1e-5):
    if y_pred is None: return False
    # Ensure shapes match (broadcasting can cause false positives)
    if y_true.shape != y_pred.shape: return False
    return np.allclose(y_true, y_pred, atol=abs_tol, rtol=rel_tol)

# -----------------------------------------------------------------------------
# Setup 
# -----------------------------------------------------------------------------
experiment_spec_name = "experiment_spec_unique" #"experiment_spec_unique" # experiment_spec_all_executable

try:
    if experiment_spec_name == "experiment_spec_all_executable":
        from checkpoints.checkpoints_all_executable.experiment_spec_all_executable import experiment_spec
    elif experiment_spec_name == "experiment_spec_unique":
        from checkpoints.checkpoints_unique.experiment_spec_unique import experiment_spec
    else:
        raise ValueError(f"Unknown experiment spec name: {experiment_spec_name}")
except ImportError:
    logger.warning("No experiment spec found")
    sys.exit(0)

# -----------------------------------------------------------------------------
# Main Evaluation Loop
# -----------------------------------------------------------------------------
def main_batch():
# Define Setup
    exp_id, exp_params = get_next_pending_experiment(experiment_spec)

    args = parse_args(["--exp_name", exp_params["exp_name"], 
        "--test_sets", *exp_params["test_sets"], 
        "--device", exp_params["device"],
        "--checkpoints_dir", exp_params["output_dir"],
        "--dataset_dir", exp_params["dataset_dir"]
    ])

    # Setup Logging
    run_id = f"{args.exp_name}_seed_{args.seed}"
    run_dir = os.path.join(args.checkpoints_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    log_file = os.path.join(run_dir, "evaluation_pass_k.log")
    logging.basicConfig(
        level=logging.INFO, 
        format='%(asctime)s [%(levelname)s] %(message)s', 
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, mode='w')]
    )
    logger = logging.getLogger()

    # 1. Determine Test Sets
    if args.test_sets:
        target_splits = args.test_sets
    else:
        logger.error(f"No test sets defined for experiment {args.exp_name}")
        return

    logger.info(f"Starting evaluation for {run_id}")
    logger.info(f"Target splits: {target_splits}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info(f"Configuration: n={args.samples_per_problem}, temp={args.temperature}")

    # 2. Load Data Resources
    with open(os.path.join(args.dataset_dir, "config.json"), "r") as f:
        config = json.load(f)

    logger.info(f"Loading programs from {config['PROGRAMS_PATH']}...")
    all_programs = load_program_library(Path(config['PROGRAMS_PATH']))

    valid_indices = config['VALID_INDICES']
    valid_programs = [all_programs[i] for i in valid_indices]
    
    with open(os.path.join(args.dataset_dir, "dataset_splits.json"), "rb") as f:
        dataset_splits = json.load(f)

    # 4. Load Model
    lm_model, pe_model = load_checkpoint(run_dir, args.device)
    
    # 5. Init Tokenizer
    lib = init_library(library)
    tokenizer = TreeTokenizer(library=lib)

    # 6. Evaluation Loop
    all_results = []
    
    # Number of parallel samples
    N = args.samples_per_problem

    for split_name in target_splits:
        logger.info(f"Evaluating Split: {split_name}")
        
        if split_name not in dataset_splits:
            logger.warning(f"Split {split_name} not found in plans. Skipping.")
            continue
            
        test_indices = dataset_splits[split_name]

        ds = PointProgramDataset(
            data=valid_programs,
            active_indices=test_indices,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_num_points=args.max_num_points,
            max_num_inputs=1,
            domain_bounds=(-10, 10),
            sampling_method="uniform",
            is_training=False 
        )

        # Outer loop still loads 1 problem at a time
        loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=0) 
        
        logger.info(f"Loaded {len(ds)} test samples for split {split_name}.")

        for run_idx in range(args.num_runs):

            total_problems = 0
            sum_pass_1 = 0.0
            sum_pass_5 = 0.0
            sum_pass_10 = 0.0

            for points, tokens in tqdm(loader, desc=f"Batch Eval {split_name} [Run {run_idx+1}/{args.num_runs}]"):
                # points: (1, num_points, 2)
                points = points.to(args.device)
                
                # Ground truth data (CPU numpy)
                x_input = points[0, :, 0].cpu().numpy()
                y_true = points[0, :, 1].cpu().numpy()

                # --- PREPARE BATCH ---
                # We want to generate N samples for this single problem simultaneously.
                # Expand points: (1, P, 2) -> (N, P, 2)
                batch_points = points.expand(N, -1, -1)
                
                # Create batch of start tokens: (N, 1)
                start_tokens = torch.full(
                    (N, 1), 
                    tokenizer.bos_token_id, 
                    dtype=torch.long, 
                    device=args.device
                )

                # --- FORWARD PASS (PARALLEL) ---
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    # 1. Encode N copies of the points (Fast)
                    _, point_tokens = pe_model(points=batch_points)
                    
                    # 2. Generate N sequences at once
                    # Note: Requires `batch_generate` to be defined in Transformer class
                    gen_batch = lm_model.batch_generate(
                        idx=start_tokens,
                        extra_emb=point_tokens,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        stop_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id
                        # top_k=args.top_k,
                    )

                # --- CHECK RESULTS ---
                correct_samples_count = 0
                
                # Move to CPU for checking
                gen_batch_np = gen_batch.cpu().numpy()

                for i in range(N):
                    # Get the row
                    row = gen_batch_np[i]
                    seq = row.tolist()

                    # Safer strip BOS
                    #if len(seq) > 0 and seq[0] == tokenizer.bos_token_id:
                    #    seq = seq[1:]
                    
                    # Safer strip EOS
                    #try:
                    #    eos_idx = seq.index(tokenizer.eos_token_id)
                    #    seq = seq[:eos_idx]
                    #except ValueError:
                    #    pass # No EOS found, use full sequence

                    # Clean up Sequence
                    # 1. Strip BOS (if first token)
                    if len(seq) > 0 and seq[0] == tokenizer.bos_token_id:
                        seq = seq[1:]
                    # 2. Truncate at EOS
                    if tokenizer.eos_token_id in seq:
                        seq = seq[:seq.index(tokenizer.eos_token_id)]
                    
                    # 3. Remove PADs (if any remain after EOS, though EOS logic usually handles it)
                    seq = [t for t in seq if t != tokenizer.pad_token_id]

                    # Decode
                    program_str = tokenizer.decode(seq)

                    # Check
                    y_pred = safe_evaluate_program(program_str, x_input)
                    if is_correct_match(y_true, y_pred, args.abs_tol, args.rel_tol):
                        correct_samples_count += 1

                # --- STATS ---
                p1 = estimate_pass_at_k(N, correct_samples_count, 1)
                p5 = estimate_pass_at_k(N, correct_samples_count, 5)
                p10 = estimate_pass_at_k(N, correct_samples_count, 10)

                sum_pass_1 += p1
                sum_pass_5 += p5
                sum_pass_10 += p10
                total_problems += 1

            # Summary
            avg_pass_1 = sum_pass_1 / total_problems if total_problems > 0 else 0
            avg_pass_5 = sum_pass_5 / total_problems if total_problems > 0 else 0
            avg_pass_10 = sum_pass_10 / total_problems if total_problems > 0 else 0

            logger.info(f"Split {split_name} | Run {run_idx+1}/{args.num_runs}: pass@1={avg_pass_1:.4f}, pass@5={avg_pass_5:.4f}, pass@10={avg_pass_10:.4f}")
            
            all_results.append({
                "exp_name": args.exp_name,
                "seed": args.seed,
                "test_split": split_name,
                "run": run_idx + 1,
                "pass_at_1": avg_pass_1,
                "pass_at_5": avg_pass_5,
                "pass_at_10": avg_pass_10
            })

    df = pd.DataFrame(all_results)
    csv_path = os.path.join(run_dir, "results_pass_k_batch.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved results to {csv_path}")

if __name__ == "__main__":
     main_batch()