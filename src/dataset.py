import os 
import random
import warnings
import math

import numpy as np
import torch 
import torch.nn.functional as F
from torch.utils.data import IterableDataset

from src.sampling import uniform_rejection_sampling, gaussian_rejection_sampling, haar_sampling, haar_sampling_std_normal

class PointProgramDataset(IterableDataset):
    """
    A lightweight wrapper that iterates over a specific subset of programs 
    (defined by active_indices) and generates point data on-the-fly.
    """

    def __init__(self, 
                 data,      # List[Dict]: The full loaded program library
                 active_indices,        # List[int]: The subset of indices for THIS experiment
                 tokenizer,             # Tokenizer object
                 max_seq_len,           # int: Max tokens
                 max_num_points,        # int: Number of points to sample per function
                 max_num_inputs,        # int: Max dimension of input
                 domain_bounds,         # Tuple: (min, max) for sampling
                 sampling_method,       # str: 'uniform', 'gaussian', etc.
                 is_training=True):     # bool: Controls shuffling
        super().__init__()
        self.data = data
        self.indices = active_indices
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_num_points = max_num_points
        self.max_num_inputs = max_num_inputs
        self.domain_bounds = domain_bounds
        self.sampling_method = sampling_method
        self.is_training = is_training

    def __len__(self):
        """Returns the number of programs in this split."""
        return len(self.indices)

    def __iter__(self):
        """
        Yields (points, tokens) for the active indices.
        """
        worker_info = torch.utils.data.get_worker_info()
        
        # 1. Sharding Logic
        if worker_info is None:
            local_indices = self.indices
        else:
            per_worker = int(math.ceil(len(self.indices) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(self.indices))
            local_indices = self.indices[iter_start:iter_end]

        # 2. Shuffling Logic
        indices_to_process = list(local_indices)
        if self.is_training:
            random.shuffle(indices_to_process)

        # 3. Iteration Loop
        for idx in indices_to_process:
            try:
                program_dict = self.data[idx]
                
                # Extract Data
                prefix_notation_list = program_dict.get("prefix_notation")
                program_str = " ".join(prefix_notation_list)
                np_str_expr = program_dict.get("np_str_expr")
                num_inputs = program_dict.get("num_inputs", 1) 

                # Generate Points
                vars_list = [f"x_{i}" for i in range(num_inputs)]
                lambda_str = f"lambda {', '.join(vars_list)}: {np_str_expr}"
                lambda_func = eval(lambda_str, {'np': np})

                # Sample Points
                if self.sampling_method == "uniform":
                    input_points, output_points, is_valid = uniform_rejection_sampling(
                        func=lambda_func, input_dimension=num_inputs, bounds=self.domain_bounds, 
                        num_points=self.max_num_points, max_tries=1000, allowed_min=-1e99, allowed_max=1e99
                    )
                elif self.sampling_method == "gaussian":
                    input_points, output_points, is_valid = gaussian_rejection_sampling(
                        func=lambda_func, input_dimension=num_inputs, bounds=self.domain_bounds, 
                        num_points=self.max_num_points, max_tries=1000, allowed_min=-1e99, allowed_max=1e99
                    )
                elif self.sampling_method == "diverse":
                    input_points, output_points, is_valid = haar_sampling(
                        func=lambda_func, n_points=self.max_num_points, input_dimension=num_inputs, 
                        n_centroids=None, bounds=self.domain_bounds, max_trials=1000, rotate=True, 
                        offset=None, scale=1
                    )
                elif self.sampling_method == "diverse_standard_normal_distribution":
                    input_points, output_points, is_valid = haar_sampling_std_normal(
                        func=lambda_func, n_points=self.max_num_points, input_dimension=num_inputs, 
                        n_centroids=None, bounds=self.domain_bounds, max_trials=1000, rotate=True, 
                        offset=None, scale=1
                    )

                else:
                    # Fallback or error
                    raise ValueError(f"Unknown sampling method: {self.sampling_method}")

                if not is_valid:
                    # If sampling fails (e.g., function undefined in domain), skip this sample
                    # In an iterable dataset, 'continue' just moves to the next index
                    continue

                # 5. Format Points Tensor
                if num_inputs > 0:
                    points = np.column_stack((input_points, output_points)) 
                else:
                    points = output_points.reshape(-1, 1)

                points = torch.from_numpy(points).float()

                # Pad Points: (N, max_num_inputs + 1)
                pad_dim = (self.max_num_inputs + 1) - (num_inputs + 1)
                if pad_dim > 0:
                    points = F.pad(points, (0, pad_dim))

                # 6. Tokenize Program
                tokens = self.tokenizer.encode(program_str)
                tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
                
                # Pad Tokens
                if len(tokens) < self.max_seq_len:
                    tokens = tokens + [self.tokenizer.pad_token_id] * (self.max_seq_len - len(tokens))
                else:
                    tokens = tokens[:self.max_seq_len] # Truncate if too long
                
                tokens = torch.tensor(tokens, dtype=torch.long)

                yield points, tokens

            except Exception as e:
                continue