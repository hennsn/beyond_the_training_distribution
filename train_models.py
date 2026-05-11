import os
import sys
import math
import time
import json
import pickle
import logging
import argparse
import random
from pathlib import Path
from contextlib import nullcontext

import torch
import numpy as np

# Internal imports
from src.models.modeling_language_model import Transformer, ModelArgs
from src.models.modeling_point_encoder import PointEncoder, PEModelArgs
from src.tokenizer import TreeTokenizer
from src.expression_library import library
from src.utils import load_program_library, init_library
from src.dataset import PointProgramDataset

# -----------------------------------------------------------------------------
# Configuration & CLI
# -----------------------------------------------------------------------------
def parse_args(arg_list=None):
    parser = argparse.ArgumentParser(description="Train Models on Semantic/Syntactic Splits")
    
    # Experiment Config
    parser.add_argument("--exp_name", type=str, required=True, help="Key in dataset_splits.json (e.g. 'train_natural')")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on (cuda:0, cuda:1, cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Paths
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--dataset_dir", type=str, default="./datasets", help="Root dataset directory")
    
    # Hyperparameters
    parser.add_argument("--max_iters", type=int, default=60000, help="Total training steps") #  
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--eval_interval", type=int, default=100, help="Steps between validation")
    parser.add_argument("--eval_iters", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Max learning rate") # 5e-4
    parser.add_argument("--resume", type=bool, default=False, help="Resume training from a checkpoint")
    
    # Model Architecture 
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--multiple_of", type=int, default=64)
    parser.add_argument("--max_seq_len_train_tokens", type=int, default=256)
    parser.add_argument("--warmup_iters", type=int, default=100)

    # Experimental Setups 
    parser.add_argument("--max_num_points", type=int, default=255)
    parser.add_argument("--train_set", type=str, required=True)
    
    return parser.parse_args(arg_list)

# -----------------------------------------------------------------------------
# The Experiment List
# -----------------------------------------------------------------------------
def get_next_pending_experiment(experiment_spec):
    """
    Returns the first (exp_id, exp_params) where training_done == False.
    If all experiments are completed, returns (None, None).
    """ 
    for exp_id, exp_list in experiment_spec.items():
        for exp_params in exp_list:
            if not exp_params.get("training_done", False):
                return exp_id, exp_params
    return None, None

experiment_spec_name = "experiment_spec_unique" #experiment_spec_unique" # experiment_spec_all_executable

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

# Set GPU
exp_idx, exp_params = get_next_pending_experiment(experiment_spec)
args = parse_args([
    "--exp_name", exp_params["exp_name"], 
    "--device", exp_params["device"], 
    "--train_set", exp_params["train_set"],
    "--dim", str(exp_params["dim"]),
    "--n_heads", str(exp_params["n_heads"]),
    "--n_layers", str(exp_params["n_layers"]),
    "--multiple_of", str(exp_params["multiple_of"]),
    "--batch_size", str(exp_params["batch_size"]),
    "--max_iters", str(exp_params["max_iters"]),
    "--output_dir", exp_params["output_dir"],
    "--dataset_dir", exp_params["dataset_dir"]
    ])

# -----------------------------------------------------------------------------
# Setup & Logging
# -----------------------------------------------------------------------------
# Unique Run Name: exp_name + seed
run_name = f"{args.exp_name}_seed_{args.seed}"
run_dir = os.path.join(args.output_dir, run_name)
os.makedirs(run_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(run_dir, "train.log"), mode='w')
    ]
)
logger = logging.getLogger()

logger.info(f"Using experiment spec: {experiment_spec_name}")
logger.info(f"Starting Run: {run_name} on {args.device}")
logger.info(f"Arguments: {vars(args)}")

# Seeding
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Device context
device_type = "cuda" if "cuda" in args.device else "cpu"
dtype = "bfloat16" # Hardcoded preference for stability
ptdtype = torch.bfloat16
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
with open(os.path.join(args.dataset_dir, "config.json"), "r") as f:
    config = json.load(f)

# 1. Load Programs
logger.info(f"Loading programs from {config['PROGRAMS_PATH']}...")
all_programs = load_program_library(Path(config['PROGRAMS_PATH']))

# 2. Load Metadata
valid_indices = config['VALID_INDICES']

# Create mapping: valid_index_int -> program_dict
# This optimization prevents re-indexing lists constantly
valid_programs = [all_programs[i] for i in valid_indices]

# 3. Load Experiment Plans
with open(os.path.join(args.dataset_dir, "dataset_splits.json"), "rb") as f:
    dataset_splits = json.load(f)

if args.train_set not in dataset_splits:
    raise ValueError(f"Training Set {args.train_set} not found in plans. Available: {list(dataset_splits.keys())}")

# 4. Create Train/Val Split (Robust 90/10)
full_indices = dataset_splits[args.train_set]
num_total = len(full_indices)

# Robustness check: Ensure we have enough data to split
if num_total < 50:
    logger.warning(f"Very small dataset ({num_total}). Using 50/50 split for safety.")
    split_idx = int(0.5 * num_total)
else:
    split_idx = int(0.9 * num_total)

# Shuffle deterministically before splitting
# Note: indices in JSON are already specific to the experiment, so we just need 
# to shuffle to pick a random 10% for validation
rng = random.Random(args.seed)
rng.shuffle(full_indices)

train_indices = full_indices[:split_idx]
val_indices = full_indices[split_idx:]

logger.info(f"Data Split: Train={len(train_indices)}, Val={len(val_indices)}")

# 5. Instantiate Datasets
library = init_library(library)
tokenizer = TreeTokenizer(library=library) 

common_ds_args = dict(
    data=valid_programs, # The dataset class will index into this list
    tokenizer=tokenizer,
    max_seq_len=args.max_seq_len_train_tokens,        # Train token length
    max_num_points=args.max_num_points,
    max_num_inputs=1,
    domain_bounds=(-10, 10),
    sampling_method="uniform"
)

train_dataset = PointProgramDataset(active_indices=train_indices, is_training=True, **common_ds_args)
val_dataset = PointProgramDataset(active_indices=val_indices, is_training=False, **common_ds_args)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True)

# Helper for infinite training loop
def infinite_loader(dataloader):
    while True:
        for batch in dataloader:
            yield batch

train_iter = infinite_loader(train_loader)

# -----------------------------------------------------------------------------
# Model Initialization
# -----------------------------------------------------------------------------
# Hyperparams 

if not args.resume:
    logger.info(f"Initializing a new model from scratch ...")
    iter_num = 0
    best_val_loss = 1e9

    lm_model_args = dict(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_heads,
        vocab_size=len(tokenizer.get_vocab()),
        multiple_of=args.multiple_of,
        norm_eps=1e-5,
        max_seq_len=2048, 
        dropout=0.0,
        pad_token_id=tokenizer.pad_token_id,
    )

    pe_model_args = dict(
        point_dim=2, # 1 input + 1 output
        dim=args.dim,
        n_layers=1, #args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_heads,
        multiple_of=args.multiple_of,
        norm_eps=1e-5,
        max_seq_len=2048,
        dropout=0.0,
        order="squashed_magnitude_order",
        center="None",
    )

    lm_config = ModelArgs(**lm_model_args)
    lm_model = Transformer(lm_config).to(args.device)

    pe_config = PEModelArgs(**pe_model_args)
    pe_model = PointEncoder(pe_config).to(args.device)

    # Optimizer
    parameters = [p for p in lm_model.parameters() if p.requires_grad] + \
                [p for p in pe_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate) #weight_decay=1e-1) 

else:
    logger.info(f"Resuming training from checkpoint ...")

    ckpt_path = os.path.join(run_dir, "best_ckpt.pt")

    logging.info(f"Loading checkpoint: {ckpt_path}") 
    checkpoint = torch.load(ckpt_path, map_location=args.device)

    iter_num = checkpoint["iter_num"]
    best_val_loss = checkpoint["best_val_loss"]
    
    # Load LM
    lm_model_args = ModelArgs(**checkpoint["lm_model_args"])
    lm_model = Transformer(lm_model_args).to(args.device)
    
    state_dict = checkpoint["lm_model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    lm_model.load_state_dict(state_dict)

    # Load PE
    pe_model_args = PEModelArgs(**checkpoint["pe_model_args"])
    pe_model = PointEncoder(pe_model_args).to(args.device)
    state_dict = checkpoint["pe_model"]
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    pe_model.load_state_dict(state_dict)

    # Optimizer
    parameters = [p for p in lm_model.parameters() if p.requires_grad] + \
                [p for p in pe_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate) #weight_decay=1e-1) 
    optimizer.load_state_dict(checkpoint["optimizer"])

# Scaler
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))  

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def clamp_to_bfloat16_range(tensor):
    min_val = -3.3895313892515355e+30
    max_val = 3.3895313892515355e+30
    return torch.clamp(tensor, min_val, max_val)

def get_lr(it):
    warmup_iters = args.warmup_iters
    lr_decay_iters = args.max_iters
    min_lr = args.learning_rate / 10
    
    if it < warmup_iters:
        return args.learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (args.learning_rate - min_lr)

@torch.no_grad()
def estimate_loss():
    out = {}
    lm_model.eval()
    pe_model.eval()
    
    # Evaluate on Train (Subset) and Val (Full)
    # We take a fixed number of batches to estimate
    eval_iters = args.eval_iters
    
    for split, loader in [("train", train_loader), ("val", val_loader)]:
        losses = []
        iter_loader = iter(loader)
        
        for _ in range(eval_iters):
            try:
                points, tokens = next(iter_loader)
            except StopIteration:
                break
                
            points = points.to(args.device, non_blocking=True)
            tokens = tokens.to(args.device, non_blocking=True)
            X, Y = tokens[:, :-1], tokens[:, 1:].clone()
            
            with ctx:
                points = clamp_to_bfloat16_range(points).to(dtype=ptdtype)
                _, point_tokens = pe_model(points=points)
                loss = lm_model(tokens=X, extra_emb=point_tokens, targets=Y)
                loss = lm_model.last_loss
            losses.append(loss.item())
            
        out[split] = np.mean(losses) if losses else 0.0
        
    lm_model.train()
    pe_model.train()
    return out

# -----------------------------------------------------------------------------
# Training Loop
# -----------------------------------------------------------------------------
t0 = time.time()

while iter_num <= args.max_iters:
    # 1. Update LR
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # 2. Evaluation & Checkpointing
    if iter_num % args.eval_interval == 0:
        losses = estimate_loss()
        logger.info(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            checkpoint = {
                "lm_model": lm_model.state_dict(),
                "pe_model": pe_model.state_dict(),
                "lm_model_args": lm_model_args,
                "pe_model_args": pe_model_args,
                "optimizer": optimizer.state_dict(),
                "iter_num": iter_num,
                "config": vars(args),
                "best_val_loss": best_val_loss
            }
            logger.info(f"saving checkpoint to {run_dir}")
            torch.save(checkpoint, os.path.join(run_dir, "best_ckpt.pt"))

    # 3. Training Step
    try:
        points, tokens = next(train_iter)
    except StopIteration:
        # Should not happen with infinite loader, but for safety
        train_iter = infinite_loader(train_loader)
        points, tokens = next(train_iter)

    points = points.to(args.device, non_blocking=True)
    tokens = tokens.to(args.device, non_blocking=True)
    X, Y = tokens[:, :-1], tokens[:, 1:].clone()

    with ctx:
        points = clamp_to_bfloat16_range(points).to(dtype=ptdtype)
        _, point_tokens = pe_model(points=points)
        loss = lm_model(tokens=X, extra_emb=point_tokens, targets=Y)
        loss = lm_model.last_loss

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # 4. Logging
    if iter_num % 100 == 0:
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        logger.info(f"iter {iter_num}: loss {loss.item():.4f}, time {dt:.2f}s")

    iter_num += 1

logger.info("Training Finished.")