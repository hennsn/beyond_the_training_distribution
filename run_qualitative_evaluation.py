import os
import sys
import json
import logging
import argparse
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from typing import List

# Internal imports (matching your environment)
from src.models.modeling_language_model import Transformer, ModelArgs
from src.models.modeling_point_encoder import PointEncoder, PEModelArgs
from src.tokenizer import TreeTokenizer
from src.expression_library import library
from src.utils import load_program_library, init_library
from src.dataset import PointProgramDataset

# -----------------------------------------------------------------------------
# Math / Eval Helpers
# -----------------------------------------------------------------------------
def prefix_to_numpy_str(prefix_list: List[str]) -> str:
    """
    Converts a prefix notation list into a NumPy string expression.
    """
    numpy_functions = {
        "add": lambda x, y: f"np.add({x}, {y})",
        "mult": lambda x, y: f"np.multiply({x}, {y})",
        "negative": lambda x: f"np.negative({x})",
        "inv": lambda x: f"np.divide(1, {x})",
        "log": lambda x: f"np.log({x})",
        "exp": lambda x: f"np.exp({x})",
        "sin": lambda x: f"np.sin({x})",
        "cos": lambda x: f"np.cos({x})",
        "square": lambda x: f"np.square({x})",
        "sqrt": lambda x: f"np.sqrt({x})",
    }

    stack = []
    # Process right to left
    for element in reversed(prefix_list):
        if element in numpy_functions:
            func = numpy_functions[element]
            arity = func.__code__.co_argcount
            if len(stack) < arity:
                raise ValueError(f"Not enough operands for operator '{element}'")
            operands = [stack.pop() for _ in range(arity)]
            result_str = func(*reversed(operands))
            stack.append(result_str)
        else:
            stack.append(element)

    if len(stack) != 1:
        raise ValueError("Invalid prefix notation")

    return stack[0]

def get_operators_and_length(program_str):
    """
    Analyzes the ground truth program string.
    Returns:
        length (int): Number of tokens
        ops (str): Comma-separated list of operators found
    """
    # Define the set of operators we care about
    known_ops = {
        "add", "mult", "negative", "inv", "log", "exp", 
        "sin", "cos", "square", "sqrt"
    }
    
    tokens = program_str.split(" ")
    length = len(tokens)
    
    # Filter for known operators and sort for consistency
    found_ops = sorted(list(set([t for t in tokens if t in known_ops])))
    
    return length, ",".join(found_ops)

def calculate_mse(y_true, y_pred):
    """
    Calculates Mean Squared Error, handling potential NaNs/Infs.
    """
    if y_pred is None:
        return float('inf')
    
    # Check shape mismatch
    if y_true.shape != y_pred.shape:
        return float('inf')
        
    sq_diff = (y_true - y_pred) ** 2
    mse = np.mean(sq_diff)
    
    if not np.isfinite(mse):
        return float('inf')
        
    return mse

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

def is_correct_match(y_true, y_pred, abs_tol=1e-5, rel_tol=1e-4):
    if y_pred is None: return False
    if y_true.shape != y_pred.shape: return False
    return np.allclose(y_true, y_pred, atol=abs_tol, rtol=rel_tol)

# -----------------------------------------------------------------------------
# Configuration & Loading
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Qualitative Analysis of Model Predictions")
    
    #parser.add_argument("--exp_name", type=str, required=True, help="Experiment name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints/checkpoints_unique")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/artifacts_unique")
    
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--samples_per_problem", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    
    # Evaluation tolerance
    parser.add_argument("--abs_tol", type=float, default=1e-5)
    parser.add_argument("--rel_tol", type=float, default=1e-4)

    # Dataset params
    #parser.add_argument("--test_sets", type=str, nargs="+", required=True)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--max_num_points", type=int, default=255)
    
    return parser.parse_args()

def load_checkpoint(run_dir, device):
    ckpt_path = os.path.join(run_dir, "best_ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        
    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    lm_args = ModelArgs(**checkpoint["lm_model_args"])
    lm_model = Transformer(lm_args).to(device)
    
    # Clean state dict
    state_dict = checkpoint["lm_model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    lm_model.load_state_dict(state_dict)

    pe_args = PEModelArgs(**checkpoint["pe_model_args"])
    pe_model = PointEncoder(pe_args).to(device)
    state_dict = checkpoint["pe_model"]
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    pe_model.load_state_dict(state_dict)

    lm_model.eval()
    pe_model.eval()
    return lm_model, pe_model

# -----------------------------------------------------------------------------
# Main Analysis Logic
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    
    # Setup Paths
    exp_name = "exp_1_train_syn_uniform" #"exp_1_train_syn_uniform" #"exp_1_train_sem_uniform" #"exp_1_train_natural"
    test_sets = ["test_natural", "test_sem_uniform", "test_syn_uniform"]
    run_id = f"{exp_name}_seed_{args.seed}"
    run_dir = os.path.join(args.checkpoints_dir, run_id)
    if not os.path.exists(run_dir):
        print(f"Error: Run directory {run_dir} does not exist.")
        return

    # Logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()
    
    # Load Data Resources
    with open(os.path.join(args.dataset_dir, "config.json"), "r") as f:
        config = json.load(f)

    logger.info("Loading program library...")
    all_programs = load_program_library(Path(config['PROGRAMS_PATH']))
    valid_indices = config['VALID_INDICES']
    valid_programs = [all_programs[i] for i in valid_indices]
    
    with open(os.path.join(args.dataset_dir, "dataset_splits.json"), "rb") as f:
        dataset_splits = json.load(f)

    # Load Model
    lm_model, pe_model = load_checkpoint(run_dir, args.device)
    
    # Init Tokenizer
    lib = init_library(library)
    tokenizer = TreeTokenizer(library=lib)

    # Storage for analysis data
    qualitative_data = []
    
    N = args.samples_per_problem

    for split_name in test_sets:
        logger.info(f"Analyzing Split: {split_name}")
        
        if split_name not in dataset_splits:
            logger.warning(f"Split {split_name} not found. Skipping.")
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

        loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=0)
        
        for batch_idx, (points, tokens) in enumerate(tqdm(loader, desc=f"Analyzing {split_name}")):
            # --- 1. Analyze Ground Truth ---
            # Remove padding and decode GT
            gt_token_list = tokens[0].tolist()
            # Filter out padding if any (assuming 0 is not used or handled by special token, 
            # but usually pad_token_id is in tokenizer)
            if hasattr(tokenizer, 'pad_token_id'):
                gt_token_list = [t for t in gt_token_list if t != tokenizer.pad_token_id]
            
            gt_str = tokenizer.decode(gt_token_list)
            
            # Clean GT string (remove SOS/EOS artifacts for pure analysis if needed)
            # The tokenizer.decode might leave them or not depending on implementation.
            # We assume space separated string here.
            gt_length, gt_ops = get_operators_and_length(gt_str)

            # Prepare Inputs
            points = points.to(args.device)
            x_input = points[0, :, 0].cpu().numpy()
            y_true = points[0, :, 1].cpu().numpy()

            # --- 2. Generate Predictions (Batch) ---
            batch_points = points.expand(N, -1, -1)
            start_tokens = torch.full((N, 1), tokenizer.bos_token_id, dtype=torch.long, device=args.device)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, point_tokens = pe_model(points=batch_points)
                gen_batch = lm_model.batch_generate(
                    idx=start_tokens,
                    extra_emb=point_tokens,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    stop_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id
                )

            gen_batch_np = gen_batch.cpu().numpy()

            # --- 3. Evaluate Predictions ---
            mse_list = []
            is_solved = False
            first_solution_program_str = None
            
            for i in range(N):
                row = gen_batch_np[i]
                seq = row.tolist()
                
                # Strip BOS
                if len(seq) > 0 and seq[0] == tokenizer.bos_token_id:
                    seq = seq[1:]
                # Strip EOS and PAD
                if tokenizer.eos_token_id in seq:
                    seq = seq[:seq.index(tokenizer.eos_token_id)]
                seq = [t for t in seq if t != tokenizer.pad_token_id]

                program_str = tokenizer.decode(seq)

                # Eval
                y_pred = safe_evaluate_program(program_str, x_input)
                
                # Check correctness
                if is_correct_match(y_true, y_pred, args.abs_tol, args.rel_tol):
                    is_solved = True
                    first_solution_program_str = program_str
                    # If solved, the error is effectively 0 (or within tolerance)
                    mse_list.append(0.0)
                else:
                    # Calculate MSE for failed attempts
                    mse = calculate_mse(y_true, y_pred)
                    mse_list.append(mse)

            # --- 4. Aggregate Results ---
            # Filter infinite MSEs to find the "best attempt"
            valid_mses = [m for m in mse_list if m != float('inf')]
            
            if is_solved:
                best_mse = 0.0
            elif valid_mses:
                best_mse = min(valid_mses)
            else:
                best_mse = float('inf') # All syntax errors or infinite predictions

            qualitative_data.append({
                "exp_name": exp_name,
                "split": split_name,
                "problem_idx": batch_idx, # Relative to split
                "gt_length": gt_length,
                "gt_ops": gt_ops,
                "is_solved": is_solved,
                "program_str": first_solution_program_str,
                "best_mse": best_mse,
                # Optional: fraction of syntax errors can be inferred if best_mse is inf
            })

    # Save Results
    df = pd.DataFrame(qualitative_data)
    out_path = os.path.join(run_dir, "results_qualitative_analysis.csv")
    df.to_csv(out_path, index=False)
    logger.info(f"Qualitative analysis saved to {out_path}")

if __name__ == "__main__":
    main()