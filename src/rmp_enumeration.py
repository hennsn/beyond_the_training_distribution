# ---------------------------------------------------------------------------------------------------------------------------------
# IMPORTS 
# ---------------------------------------------------------------------------------------------------------------------------------
import itertools 
from collections import defaultdict
import logging
import time 
import multiprocessing
from typing import List, Union, Any, Dict, Set, Tuple, Optional
import random

import sympy as sp
import numpy as np
from tqdm import tqdm
import xxhash

from src.abstraction_catalog import expand_tree_to_primitives
from src.tree import string_to_tree

# ---------------------------------------------------------------------------------------------------------------------------------
# UTILS 
# ---------------------------------------------------------------------------------------------------------------------------------

def calculate_num_rmps_at_length(
    L: int, D: int, num_unary_ops: int, num_binary_ops: int
) -> float:
    """
    Calculates the number of RMPs of exactly a given length L.

    This function implements the closed-form expression for S_D(L).

    Args:
        L (int): The exact length (number of lines/ops) of the programs.
        D (int): The input dimension (e.g., number of variables like x_0, x_1).
        num_unary_ops (int): The number of available unary instructions (e.g., sin, exp).
        num_binary_ops (int): The number of available binary instructions (e.g., add, mult).

    Returns:
        float: The total number of unique RMPs of length L. The number can be
               extremely large, so a float is used for representation.

    Raises:
        ValueError: If L, D are not positive integers or if op counts are negative.
    """
    # --- Input Validation ---
    if not isinstance(L, int) or L < 1:
        raise ValueError("Length L must be a positive integer.")
    if not isinstance(D, int) or D < 1:
        raise ValueError("Dimension D must be a positive integer.")
    if not isinstance(num_unary_ops, int) or num_unary_ops < 0:
        raise ValueError("Number of unary ops cannot be negative.")
    if not isinstance(num_binary_ops, int) or num_binary_ops < 0:
        raise ValueError("Number of binary ops cannot be negative.")

    total_rmps = 1.0  # Use float for potentially huge numbers

    for j in range(L):
        # This is the term inside the product for a given j
        term = (D + j) * (num_unary_ops + num_binary_ops * (D + j - 1) / 2.0)
        
        # In the very first step (j=0), if D=1, the binary part is zero, which is correct
        # as you can't form a binary operation with only one available variable (x_0).
        if term <= 0 and (num_unary_ops > 0 or num_binary_ops > 0):
            # This can happen if D=1, j=0, and num_unary_ops=0. No programs can be formed.
            return 0.0

        total_rmps *= term

    return total_rmps

def calculate_total_rmps_up_to_length(
    max_L: int, D: int, num_unary_ops: int, num_binary_ops: int
) -> float:
    """
    Calculates the total number of RMPs for all lengths from 1 up to max_L.

    This is a convenience function that sums the results of
    `calculate_num_rmps_at_length` for L = 1, 2, ..., max_L.

    Args:
        max_L (int): The maximum length of the programs to consider.
        D (int): The input dimension.
        num_unary_ops (int): The number of available unary instructions.
        num_binary_ops (int): The number of available binary instructions.

    Returns:
        float: The cumulative number of RMPs with length at most max_L.
    """
    if not isinstance(max_L, int) or max_L < 0:
         raise ValueError("Maximum length max_L must be a non-negative integer.")
    
    if max_L == 0:
        return 0.0 # No programs with 1 or more ops

    total_rmps = 0.0
    for l in range(1, max_L + 1):
        total_rmps += calculate_num_rmps_at_length(
            L=l,
            D=D,
            num_unary_ops=num_unary_ops,
            num_binary_ops=num_binary_ops,
        )
    return total_rmps

operations = {
        "add": np.add,  # Use NumPy addition
        "sub": np.subtract,  # Use NumPy subtraction
        "mult": np.multiply,  # Use NumPy multiplication
        "div": np.divide, # Use NumPy division
        "negative": np.negative,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "log": np.log,
        "square": np.square,  # Define square
        "cube": lambda x: np.power(x, 3),  # Define cube
        "sqrt": np.sqrt,
        "abs": np.abs,
        "sign": np.sign,
        "inv": lambda x: 1/x,
        "tanh": np.tanh
}


def sympy_expr_to_dag_dict(expr) -> dict:
    dag_dict = {}

    sympy_expr_to_node_name_mapping = {
        "Add":"add", 
        "Mul":"mult",
        #"Sub":"sub", 
        #"Div": "div", 
        "log":"log", 
        "exp":"exp", 
        "sin":"sin", 
        "cos":"cos", 
        "sqrt":"sqrt", 
    }

def dag_to_prefix_notation_lst(dag_dict, root_node_id):
    """Convert a DAG into prefix notation directly.

    Args:
        dag_dict (dict): The DAG representation.
        root_node_id (int): Root node label. = label of the output node of the dag. 

    Returns:
        list: A list of strings in prefix notation.
    """

    prefix_list = []

    def traverse_node(node_id):
        node_obj = dag_dict[node_id]
        node_name = node_obj['node_name']
        children_ids = node_obj['children_ids']

        # Add the current node to the prefix list
        prefix_list.append(node_name)

        # Recursively process children
        for child_id in children_ids: 
            if child_id in dag_dict:
                traverse_node(child_id)  # Recursive call for intermediate/leaf nodes

    # Start traversal from the root
    traverse_node(root_node_id)

    return prefix_list  

def prefix_to_sympy(prefix_list: List[str]) -> Any:
    """
    Converts a prefix notation list into a SymPy expression.

    Args:
        prefix_list: A list of strings representing the prefix notation.
        sympy_functions: A dictionary mapping operators to SymPy functions.

    Returns:
        A SymPy expression representing the input prefix notation.
    """
    # Define SymPy functions
    sympy_functions = {
            "add": lambda x, y: sp.Add(x,y), 
            "mult": lambda x, y: sp.Mul(x,y),
            "negative": lambda x: -x, 
            "inv": lambda x: 1/x,
            "log": lambda x: sp.log(x),
            "exp": lambda x: sp.exp(x),
            "sin": lambda x: sp.sin(x),
            "cos": lambda x: sp.cos(x),
            "square": lambda x: x**2,
            "sqrt": lambda x: x**0.5,
    }

    stack = []
    
    # Process the list from right to left
    for element in reversed(prefix_list):
        if element in sympy_functions:
            # Operator: Determine the arity based on the function signature
            func = sympy_functions[element]
            arity = func.__code__.co_argcount  # Number of arguments the function takes
            
            # Ensure there are enough operands
            if len(stack) < arity:
                raise ValueError(f"Not enough operands for operator '{element}'")
            
            # Pop the required number of operands and apply the operator
            operands = [stack.pop() for _ in range(arity)]
            result = func(*reversed(operands))  # Reverse to maintain order
            stack.append(result)
        else:
            # Operand: Assume it's a variable and convert to a SymPy symbol
            stack.append(sp.symbols(element))

    # At the end, the stack should have exactly one element (the final expression)
    if len(stack) != 1:
        raise ValueError("Invalid prefix notation: could not build a single expression.")
    
    return stack[0]

def prefix_to_numpy_str(prefix_list: List[str]) -> str:
    """
    Converts a prefix notation list into a NumPy string expression.

    Args:
        prefix_list: A list of strings representing the prefix notation.

    Returns:
        A string representing the NumPy expression.
    """
    # Define NumPy string functions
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

    # Process the list from right to left
    for element in reversed(prefix_list):
        if element in numpy_functions:
            # Operator: Determine arity and apply string function
            func = numpy_functions[element]
            arity = func.__code__.co_argcount

            if len(stack) < arity:
                raise ValueError(f"Not enough operands for operator '{element}'")

            operands = [stack.pop() for _ in range(arity)]
            result_str = func(*reversed(operands)) # Apply string function, get string result
            stack.append(result_str)
        else:
            # Operand: Treat as string variable name
            stack.append(element) # Just append the string as is

    if len(stack) != 1:
        raise ValueError("Invalid prefix notation: could not build a single expression.")

    return stack[0] # The final result is a string expression

def get_operator_choices_from_library(library):
    """
    Extracts operator choices grouped by arity from a library definition.
    Operator names within each arity group will be unique.
    """
    # Use defaultdict(set) to automatically handle new arities and ensure unique operator names
    operator_choices_sets = defaultdict(set)

    for function in library.values():
        try:
            operator_name = function["node_name"]
            # Assuming children_types is always present and is a list/tuple
            arity = function["arity"]
            operator_choices_sets[arity].add(operator_name) # Add to set, duplicates are ignored
        except KeyError as e:
            # Handle cases where function might not have expected keys
            logging.info(f"Warning: Skipping function due to missing key: {e} in {function}")
            continue
        except TypeError as e:
            # Handle cases where children_types might not be sized (e.g. None)
            logging.info(f"Warning: Skipping function due to type error for arity: {e} in {function}")
            continue

    # Convert sets to lists for the final output, optionally sorted for consistent ordering
    operator_choices_lists = {
        arity: sorted(list(names_set))
        for arity, names_set in operator_choices_sets.items()
    }
    
    return operator_choices_lists

def enumerate_dag_frames(num_inputs, num_intermediate_nodes, allowed_arities):
    """
    Enumerates compute DAGs with n input nodes and k intermediate nodes.
    Intermediate nodes can have arities specified in allowed_arities.
    An intermediate node always has a single output value (implicit).
    The last intermediate node (a_{k-1}) is considered the DAG's output.
    All input and intermediate nodes must contribute to this final output.

    Args:
        num_inputs (int): Number of input nodes (x_0, x_1, ...).
        num_intermediate_nodes (int): Number of intermediate computational nodes (a_0, a_1, ...).
        allowed_arities (list of int): Distinct arities that intermediate nodes can have.
                                       E.g., [1, 2] for unary or binary.
                                       Arity 0 means the node takes no parents from preceding nodes.

    Returns:
        list: A list of DAGs. Each DAG is represented as a dictionary where keys are
              node names (strings) and values are lists of parent node names.
              Example: {'a_0': ['x_0'], 'a_1': ['a_0', 'x_1']}
    """
    inputs = [f"x_{i}" for i in range(num_inputs)]
    intermediates = [f"a_{i}" for i in range(num_intermediate_nodes)]
    all_nodes = inputs + intermediates

    if num_intermediate_nodes == 0:
        # The problem defines the output as the last intermediate node.
        # If there are no intermediate nodes, there's no defined output.
        return []
    
    output_node = intermediates[-1]

    # Helper to find all ancestors of 'start_node' (including start_node itself)
    # Traverses upwards from start_node via parent links.
    def get_all_ancestors_of(graph_instance, start_node):
        memo = set()
        q = [start_node] # Queue for BFS-like traversal
        visited_for_q = {start_node} # Tracks nodes added to q to avoid cycles/redundancy

        head = 0
        while head < len(q):
            current_node = q[head]
            head += 1
            
            memo.add(current_node) # Add current node to ancestors set

            # Explore parents of current_node
            for parent in graph_instance.get(current_node, []): # .get for safety
                if parent not in visited_for_q:
                    visited_for_q.add(parent)
                    q.append(parent)
        return memo

    # Helper to validate a fully constructed graph candidate.
    def is_valid_dag(current_graph):
        # 1. The output node must be defined in the graph.
        if output_node not in current_graph:
            return False

        # 2. All nodes (inputs and all intermediates) must be ancestors of the output_node.
        ancestors_of_output = get_all_ancestors_of(current_graph, output_node)
        for node_label in all_nodes:
            if node_label not in ancestors_of_output:
                return False
        
        # 3. Acyclicity is guaranteed by the construction order in build_dag_recursive.
        return True

    # Recursive function to build DAGs.
    def build_dag_recursive(current_intermediate_idx, current_graph_state):
        # Base case: All intermediate nodes have been assigned parents.
        if current_intermediate_idx == num_intermediate_nodes:
            if is_valid_dag(current_graph_state):
                return [current_graph_state.copy()] # Found a valid DAG
            else:
                return [] # This graph configuration is not valid

        dags_found_this_path = []
        node_to_define = intermediates[current_intermediate_idx]
        
        # Potential parents: all inputs + previously defined intermediate nodes.
        potential_parents = inputs + intermediates[:current_intermediate_idx]
        
        # Ensure node_to_define is not lingering from a failed previous path within this call stack
        # This is primarily handled by the del statement at the end.
        # Iterating over a copy of allowed_arities or a set if modifications are needed.
        # For now, assume allowed_arities is a list of distinct integers.

        # Try arity 0 if it's in allowed_arities
        if 0 in allowed_arities:
            current_graph_state[node_to_define] = []
            dags_found_this_path.extend(
                build_dag_recursive(current_intermediate_idx + 1, current_graph_state)
            )
            # The key current_graph_state[node_to_define] will be cleaned up by `del` later.

        # Try all other positive arities specified.
        for arity in allowed_arities:
            if arity == 0: # Handled above or skip if 0 was not in allowed_arities initially.
                continue 
            
            if len(potential_parents) < arity:
                continue # Not enough available parents for this arity.

            # Iterate over all combinations of 'arity' parents.
            for parent_combination in itertools.combinations(potential_parents, arity):
                current_graph_state[node_to_define] = list(parent_combination)
                dags_found_this_path.extend(
                    build_dag_recursive(current_intermediate_idx + 1, current_graph_state)
                )
                # The assignment to current_graph_state[node_to_define] is overwritten in the next iteration,
                # or cleaned up by the `del` statement at the end of this function call.
        
        # Backtrack: Remove the definition of node_to_define from the current_graph_state.
        # This ensures that when the function returns (unwinds the stack),
        # the current_graph_state is restored to its state *before* this node was defined/explored,
        # allowing other branches of recursion (e.g., for different choices for a *previous* node)
        # to proceed with a clean state.
        if node_to_define in current_graph_state:
            del current_graph_state[node_to_define]
            
        return dags_found_this_path

    # Initial call to the recursive DAG builder.
    # Graph starts empty. We begin by defining parents for the 0-th intermediate node.
    if not allowed_arities and num_intermediate_nodes > 0 :
         # If no arities are allowed and we need to build intermediate nodes, no DAGs can be formed.
         # The recursive function would handle this naturally (loops over arities won't run),
         # but this is an early exit.
        return []

    return build_dag_recursive(0, {})


def get_operator_combinations(arity_list, operator_choices):    
    """
    Map each arity to its corresponding operator list
    operator_choices = {1: unary_ops, 2: binary_ops}
    """
    # For each arity in the list, get the corresponding operator options
    choices = [operator_choices[arity] for arity in arity_list]
    
    # Use product to generate all possible combinations
    all_combinations = list(itertools.product(*choices))
    
    # Convert tuples to lists for cleaner output
    return [list(combo) for combo in all_combinations]


# ---------------------------------------------------------------------------------------------------------------------------------
# MINIMUM LIBRARY ENUMERATION 
# ---------------------------------------------------------------------------------------------------------------------------------

# --- Global variables for worker processes ---
_global_X = None
_global_primitive_library = None
_global_abstraction_library = None
_global_operator_arities = None

def rmp_finer_worker_init(X, primitive_library, abstraction_library, operator_arities):
    global _global_X, _global_primitive_library, _global_abstraction_library, _global_operator_arities
    _global_X = X
    _global_primitive_library = primitive_library
    _global_abstraction_library = abstraction_library
    _global_operator_arities = operator_arities

def evaluate_concrete_dag(
    dag_frame_struct: dict, # e.g., {'a_0': ['x_0'], 'a_1': ['a_0', 'x_1']}
    rmp_operator_instance: list, # e.g., ['sin', 'add']
    num_inputs_for_lambda: int,
    intermediate_node_keys_ordered: list, # e.g., ['a_0', 'a_1'] to map rmp_operator_instance
    # These are now from globals: X, primitive_library, abstraction_library, operator_arities
):
    """
    Evaluates a single, fully specified DAG (structure + operators).
    This function contains the core logic previously in the loop of check_rmp.
    """
    instance_dag_dict = {}
    # Add input nodes based on num_inputs_for_lambda. This ensures lambda X_i matches the X columns
    instance_dag_dict.update({f"x_{i}": {"node_id": f"x_{i}", "node_name": f"x_{i}", "children_ids": []} for i in range(num_inputs_for_lambda)})

    # Add intermediate nodes
    for idx, node_key in enumerate(intermediate_node_keys_ordered):
        instance_dag_dict[node_key] = {
            "node_id": node_key,
            "node_name": rmp_operator_instance[idx], # Operator from the specific instance
            "children_ids": dag_frame_struct[node_key], # Children from the frame
        }
    
    # Determine root node (last intermediate node, assuming order or find it). enumerate_dag_frames defines a_{k-1} as output. If intermediate_node_keys_ordered is sorted like a_0, a_1, ..., then the last one is the root.
    if not intermediate_node_keys_ordered: # Should not happen if num_ops > 0
        return None 
    root_node_id = intermediate_node_keys_ordered[-1]

    prefix_notation = dag_to_prefix_notation_lst(dag_dict=instance_dag_dict, root_node_id=root_node_id)
    
    num_ops_in_dag_frame = len(intermediate_node_keys_ordered) # Ops in the frame

    # check if tree contains non primitive operators, if so -> expand them
    if any(operator_name not in _global_primitive_library for operator_name in rmp_operator_instance):
        try:
            # build tree, expand, and re-emit only primitives
            prefix_notation_hierarchical = " ".join(prefix_notation)
            root = string_to_tree(prefix_notation_hierarchical, custom_arities=_global_operator_arities)
            expanded = expand_tree_to_primitives(input_node=root, learned_abs_catalog=_global_abstraction_library, primitive_library_info=_global_primitive_library)
            prefix_notation = expanded.to_prefix_string(canonical=True).split()
        except Exception as e:
            logging.warning(f"Error during expansion: {e} for {prefix_notation}")
            return None 


    # constant handling 
    # TODO: for now we just replace all constants with 1.0 
    constants = ["c_0"]
    for idx, tok in enumerate(prefix_notation):
        if tok in constants:       # i.e. tok == "c_0" or "c_1" …
            #prefix_notation[idx] = "1"   # replace with the literal "1"
            raise Exception("Error during expansion: contains constants")

    try:
        np_str_expr = prefix_to_numpy_str(prefix_notation)
        # Ensure lambda args match the columns of X used
        lambda_args_str = ', '.join([f'x_{i}' for i in range(num_inputs_for_lambda)])
        lambda_func = eval(f"lambda {lambda_args_str}: {np_str_expr}", {'np': np})

        kwargs = {f"x_{i}": _global_X[:, i] for i in range(num_inputs_for_lambda)}
        y_pred = lambda_func(**kwargs)
    except Exception as e:
        # Catch common errors during eval or execution
        logging.debug(f"Error evaluating {np_str_expr}: {e}")
        return None

    if not isinstance(y_pred, np.ndarray) or y_pred.size == 0:
        return None

    if y_pred.ndim != 1:
        return None

    if np.iscomplexobj(y_pred):
        return None

    if np.all(np.isnan(y_pred)):
        return None

    # Finite values / NaNs / Infs checks
    finite_mask = np.isfinite(y_pred)
    finite_count = np.count_nonzero(finite_mask)

    if finite_count == 0:
        return None

    std = np.nanstd(y_pred)
    
    if std < 1e-12:
        return None
    
    if np.unique(y_pred[~np.isnan(y_pred)]).size <= 1 : # Check unique non-NaN values
        return None

    output_hash = xxhash.xxh64(np.ascontiguousarray(y_pred).tobytes()).intdigest()
    prefix_notation_str = " ".join(prefix_notation)

    return {
        "output_hash": output_hash,
        "prefix_hash": prefix_notation_str,
        "prefix_notation": prefix_notation,
        "num_inputs": num_inputs_for_lambda, # This is the num_inputs for THIS dag frame
        "num_ops": num_ops_in_dag_frame, # Ops in the original frame, not expanded tree
        "np_str_expr": np_str_expr # numpy string expression executable as a lambda function
    }


def execute_single_concrete_dag_wrapper(task_args):
    """Unpacks task arguments and calls the evaluation function."""
    dag_frame_struct, rmp_operator_instance, num_inputs_val, intermediate_node_keys = task_args
    try:
        return evaluate_concrete_dag(
            dag_frame_struct,
            rmp_operator_instance,
            num_inputs_val,
            intermediate_node_keys
        )
    except Exception as e:
        logging.error(f"Worker task failed: {task_args} with error {e}", exc_info=True)
        return None

def generate_all_individual_tasks(max_num_inputs, max_num_ops, operator_choices, allowed_arities_for_dag_enum, timeout_time, shuffle_dags=False):
    """
    Generator yielding individual (dag_frame_struct, rmp_instance, num_inputs, intermediate_keys) tasks.
    """
    task_count = 0
     # IMPORTANT: first iterate over the ops such that we enumerate dags with increasing operator count/complexity.
    for num_ops_val in range(1, max_num_ops + 1):
        for num_inputs_val in range(1, max_num_inputs + 1):

            dag_frames = enumerate_dag_frames(
                num_inputs=num_inputs_val,
                num_intermediate_nodes=num_ops_val,
                allowed_arities=allowed_arities_for_dag_enum
            )

            if shuffle_dags:
                random.shuffle(dag_frames)

            for dag_frame in dag_frames:
                if time.time() > timeout_time:
                    logging.info("Timeout reached during task generation (dag_frame loop).")
                    return

                # Ensure consistent order for mapping rmp_instance to nodes
                # Intermediate nodes are 'a_i'
                intermediate_node_keys_ordered = sorted([key for key in dag_frame.keys() if key.startswith('a_')])

                arity_list = [len(dag_frame[key]) for key in intermediate_node_keys_ordered]
                
                rmp_instances_for_frame = get_operator_combinations(arity_list, operator_choices)

                if shuffle_dags:
                    random.shuffle(rmp_instances_for_frame)

                for rmp_instance in rmp_instances_for_frame:
                    if time.time() > timeout_time:
                        logging.info("Timeout reached during task generation (rmp_instance loop).")
                        return
                    task_count += 1
                    yield (dag_frame, rmp_instance, num_inputs_val, intermediate_node_keys_ordered)
    logging.info(f"Total tasks generated: {task_count}")

def _get_all_ancestors_of(
    graph_instance: Dict[str, List[str]], 
    start_node: str, 
    all_input_nodes: List[str]
) -> Set[str]:
    """
    Finds all ancestors of start_node in the graph, including inputs.

    Args:
        graph_instance: DAG dictionary, e.g., {'a_0': ['x_0'], 'a_1': ['a_0', 'x_1']}.
                        Keys are intermediate nodes, values are their parents.
        start_node: The node (e.g., 'a_1') whose ancestors are sought.
        all_input_nodes: List of all possible input node names (e.g., ['x_0', 'x_1']).

    Returns:
        A set of node names representing all ancestors of start_node.
    """
    memo = set()
    queue = [start_node]
    visited_for_queue = {start_node}

    head = 0
    while head < len(queue):
        current_node_name = queue[head]
        head += 1
        
        memo.add(current_node_name)

        if current_node_name in graph_instance: # It's an intermediate node with defined parents
            for parent_name in graph_instance.get(current_node_name, []):
                if parent_name not in visited_for_queue:
                    visited_for_queue.add(parent_name)
                    queue.append(parent_name)
        # Input nodes (not in graph_instance keys) act as base cases for the traversal.
        
    return memo

def _sample_dag_frame_attempt(
    num_inputs: int, 
    initial_num_intermediate_nodes: int, 
    node_arities: List[int]
) -> Tuple[Optional[Dict[str, List[str]]], Optional[List[str]]]:
    """
    Attempts to sample a single DAG frame skeleton, including construction and pruning.
    This is an internal helper function.

    Args:
        num_inputs: Number of input nodes (x_0, ..., x_{n-1}).
        initial_num_intermediate_nodes: Number of intermediate nodes to start with (a_0, ..., a_{k-1}).
        node_arities: A list of arities, one for each intermediate node a_0, ..., a_{k-1}.

    Returns:
        A tuple: (final_dag_skeleton, kept_intermediate_node_names_sorted).
        - final_dag_skeleton: The DAG dictionary after pruning if successful.
        - kept_intermediate_node_names_sorted: Sorted list of kept intermediate node names.
        Returns (None, None) if construction fails or the designated output node is pruned.
    """
    if initial_num_intermediate_nodes == 0:
        return {}, [] 

    if len(node_arities) != initial_num_intermediate_nodes:
        raise ValueError("Length of node_arities must equal initial_num_intermediate_nodes.")

    input_node_names = [f"x_{i}" for i in range(num_inputs)]
    original_intermediate_node_names = [f"a_{i}" for i in range(initial_num_intermediate_nodes)]
    
    # The designated output node is the last one in the original sequence.
    designated_output_node_name = original_intermediate_node_names[-1]

    # 1. Construct initial DAG by sampling parents for each original intermediate node
    interim_dag_connections: Dict[str, List[str]] = {} 

    for i in range(initial_num_intermediate_nodes):
        current_node_name = original_intermediate_node_names[i]
        current_arity = node_arities[i]
        
        potential_parents = input_node_names + original_intermediate_node_names[:i]

        if current_arity == 0:
            interim_dag_connections[current_node_name] = []
            continue

        if len(potential_parents) < current_arity:
            return None, None # Not enough potential parents, this attempt fails.

        chosen_parents = random.sample(potential_parents, current_arity)
        interim_dag_connections[current_node_name] = chosen_parents
    
    # 2. Pruning phase: "Recursively remove all intermediary nodes that have no successor"
    current_kept_intermediate_nodes = set(original_intermediate_node_names)

    while True:
        nodes_that_have_successors = set()
        
        # A kept intermediate node `p` has a successor if it's listed as a parent
        # for any other kept intermediate node `m` (which includes the designated_output_node_name if `m` is it).
        for node_m_name in current_kept_intermediate_nodes: # `m` is a potential child (any kept node)
            parents_of_m = interim_dag_connections.get(node_m_name, []) # Get parents of `m`
            for parent_p_name in parents_of_m:
                if parent_p_name in current_kept_intermediate_nodes: # If `p` is an intermediate node and still kept
                    nodes_that_have_successors.add(parent_p_name) # Then `p` has `m` as a successor.
        
        nodes_to_prune_this_iteration = set()
        for node_to_check_name in current_kept_intermediate_nodes:
            # The designated output node itself is not pruned by the "no successor" rule,
            # as it's the graph's sink by definition for this construction.
            if node_to_check_name == designated_output_node_name:
                continue 
            
            if node_to_check_name not in nodes_that_have_successors:
                nodes_to_prune_this_iteration.add(node_to_check_name)

        if not nodes_to_prune_this_iteration:
            break # Stability reached, no more nodes to prune.
        
        current_kept_intermediate_nodes.difference_update(nodes_to_prune_this_iteration)

    if designated_output_node_name not in current_kept_intermediate_nodes:
        return None, None # Designated output node was pruned.

    # 3. Reconstruct the final DAG skeleton with only the kept intermediate nodes
    final_dag_skeleton: Dict[str, List[str]] = {}
    kept_intermediate_node_names_sorted = sorted(
        list(current_kept_intermediate_nodes), 
        key=lambda name: int(name.split('_')[1]) # Sort by original index 'a_0', 'a_1', ...
    )

    for node_name in kept_intermediate_node_names_sorted:
        # Parent lists in interim_dag_connections are based on original full set.
        # For a kept node, its parents should either be inputs or also kept intermediates.
        # This should be ensured by the pruning logic.
        original_parents = interim_dag_connections[node_name]
        for p_name in original_parents: # Sanity check
            if p_name.startswith('a_') and p_name not in current_kept_intermediate_nodes:
                logging.error(f"DAG integrity error during sampling: Kept node {node_name} has a pruned parent {p_name}. This should not happen.")
                # This would be an issue with the pruning logic if it occurs.
                return None, None # Treat as a failed sample.
        final_dag_skeleton[node_name] = original_parents
            
    return final_dag_skeleton, kept_intermediate_node_names_sorted


def sample_valid_dag_frame(
    num_inputs: int, 
    initial_num_intermediate_nodes: int, 
    allowed_arities: List[int], 
    max_attempts_per_sample: int = 100
) -> Optional[Dict[str, List[str]]]:
    """
    Samples a single, valid DAG frame skeleton using rejection sampling on top of
    the constructive + pruning method from the IJCAI 2024 paper.

    A DAG frame is considered valid if:
    1. It's constructible by the paper's method (potentially after pruning).
    2. The designated output node (a_{initial_num_intermediate_nodes-1}) remains after pruning.
    3. All original input nodes and all *kept* intermediate nodes contribute to (are ancestors of)
       this designated output node.

    Args:
        num_inputs: Number of input nodes.
        initial_num_intermediate_nodes: The number of intermediate nodes to start building with.
                                        The designated output node is a_{k-1}.
        allowed_arities: List of arities (e.g., [1, 2]) from which to choose for each node.
        max_attempts_per_sample: Max number of attempts to generate one valid DAG frame.

    Returns:
        A dag_dict (the skeleton with kept intermediate nodes as keys) if a valid one is found.
        Returns None if no valid DAG frame is found after max_attempts_per_sample.
    """
    if initial_num_intermediate_nodes < 0:
        raise ValueError("initial_num_intermediate_nodes cannot be negative.")
    if initial_num_intermediate_nodes == 0:
        return {} # An empty DAG (no operations)

    if not allowed_arities:
        logging.error("allowed_arities cannot be empty for sampling DAGs with intermediate nodes.")
        return None

    original_input_node_names = [f"x_{i}" for i in range(num_inputs)]
    # The name of the node intended to be the final output.
    designated_output_node_name = f"a_{initial_num_intermediate_nodes-1}"

    for _ in range(max_attempts_per_sample):
        # 1. Randomly choose arities for each of the `initial_num_intermediate_nodes`.
        current_node_arities = [random.choice(allowed_arities) for _ in range(initial_num_intermediate_nodes)]

        # 2. Attempt to construct the DAG skeleton and prune it.
        dag_skeleton, kept_interm_node_names = _sample_dag_frame_attempt(
            num_inputs, initial_num_intermediate_nodes, current_node_aritiesdag_to_prefix_notation_lst
        )

        if dag_skeleton is None or not kept_interm_node_names:
            continue # Construction/pruning failed; try next attempt.

        return dag_skeleton # Valid DAG frame found.

    print(
        f"Failed to sample a valid DAG frame for N_in={num_inputs}, N_ops={initial_num_intermediate_nodes} "
        f"with arities from {allowed_arities} after {max_attempts_per_sample} attempts."
    )
    return None

def generate_sampled_individual_tasks(
    max_num_inputs: int,
    max_num_ops: int,  # Max initial number of intermediate nodes for sampling
    operator_choices: dict,  # {arity: [op_name1, op_name2]}
    allowed_arities_for_dag_frame_sampling: list,  # Arities for sample_valid_dag_frame
    timeout_time: float,
    sampling_budget: int,  # Total number of (frame + specific operators) tasks to yield
    max_sampling_attempts_per_dag: int = 100
):
    """
    Generator for SAMPLED tasks, yielding a specific number of fully specified DAGs.
    A task is (dag_frame_structure, single_rmp_operator_instance, num_inputs, intermediate_keys).
    """
    tasks_yielded_count = 0

    while tasks_yielded_count < sampling_budget:
        if time.time() > timeout_time:
            logging.info(f"Timeout reached. Yielded {tasks_yielded_count}/{sampling_budget} tasks.")
            return

        # 1. Randomly sample configuration for the DAG frame
        # Ensure num_inputs_val is at least 1 if your system requires inputs.
        # If inputs can be 0 (e.g. for constants), adjust as needed.
        num_inputs_for_sampler = random.randint(1, max_num_inputs)

        # initial_num_ops_val is the number of intermediate nodes we *attempt* to create.
        # If 0-op DAGs (e.g. y = x_0) are not meaningful for your "tasks", start from 1.
        # If they are, you could start from 0, but then logic for arity_list being empty changes.
        # For now, assuming budget is for DAGs with at least one operation slot.
        if max_num_ops <= 0: # Ensure there's a possibility of having operations
            logging.warning("max_num_ops is 0 or less, cannot sample DAGs with operations.")
            return
        initial_num_ops_val = random.randint(1, max_num_ops) # Attempt at least 1 op

        # 2. Sample a single DAG frame skeleton
        original_dag_frame = sample_valid_dag_frame(
            num_inputs=num_inputs_for_sampler,
            initial_num_intermediate_nodes=initial_num_ops_val,
            allowed_arities=allowed_arities_for_dag_frame_sampling,
            max_attempts_per_sample=max_sampling_attempts_per_dag
        )

        if original_dag_frame is None:  # Sampling a valid frame failed for this attempt
            continue

        intermediate_node_keys_ordered = sorted(
            [key for key in original_dag_frame.keys() if key.startswith('a_')],
            key=lambda name: int(name.split('_')[1])
        )

        # If, after pruning, no intermediate nodes remain, this frame has no operation slots.
        # We skip it as the budget is likely for computational DAGs.
        if not intermediate_node_keys_ordered:
            continue

        # --- Input Variable Renaming Step ---
        used_input_vars_original_names = set()
        for node_key in intermediate_node_keys_ordered:
            for parent_name in original_dag_frame[node_key]:
                if parent_name.startswith('x_'):
                    used_input_vars_original_names.add(parent_name)

        sorted_used_input_vars = sorted(
            list(used_input_vars_original_names),
            key=lambda name: int(name.split('_')[1]) # Sort x_0, x_1, x_2...
        )

        num_actual_inputs_for_task = len(sorted_used_input_vars)

        # Create mapping: e.g., {'x_0': 'x_0', 'x_2': 'x_1'}
        input_remapping: Dict[str, str] = {
            original_name: f"x_{new_idx}"
            for new_idx, original_name in enumerate(sorted_used_input_vars)
        }

        remapped_dag_frame: Dict[str, List[str]] = {}
        for node_key in intermediate_node_keys_ordered: # Iterate using the keys from original_dag_frame
            original_parents = original_dag_frame[node_key]
            remapped_parents = []
            for p_name in original_parents:
                if p_name.startswith('x_'):
                    remapped_parents.append(input_remapping[p_name]) # Use remapped name
                else: # Intermediate node parent
                    remapped_parents.append(p_name)
            remapped_dag_frame[node_key] = remapped_parents
        # --- End of Input Variable Renaming Step ---

        # get arities of all nodes in dag
        arity_list = [len(remapped_dag_frame[key]) for key in intermediate_node_keys_ordered]
        
        # This check is somewhat redundant if the above `if not intermediate_node_keys_ordered:`
        # is hit, but good for safety. If intermediate_node_keys_ordered is populated,
        # arity_list should also be populated.
        if not arity_list:
            continue

        # 3. Select ONE random valid RMP instance (operator assignment) for this frame
        single_rmp_instance = []
        possible_to_instantiate = True
        for arity in arity_list:
            if arity not in operator_choices or not operator_choices[arity]:
                possible_to_instantiate = False # No operators available for this required arity
                break
            chosen_op = random.choice(operator_choices[arity])
            single_rmp_instance.append(chosen_op)

        if not possible_to_instantiate:
            continue # Could not find operators for all slots in this frame, try new frame

        # 4. Yield the fully specified task
        tasks_yielded_count += 1
        yield (remapped_dag_frame, single_rmp_instance, num_actual_inputs_for_task, intermediate_node_keys_ordered)

    print(f"Sampling budget of {sampling_budget} tasks reached. " f"Total tasks yielded: {tasks_yielded_count}.")


def precompute_dag_frames(precompute_max_inputs, precompute_max_ops, precompute_allowed_arities):
    precomputed_dag_frames_store = defaultdict(list)

    print("Starting DAG frame precomputation...")
    arity_key_for_precompute = precompute_allowed_arities

    for num_i in range(1, precompute_max_inputs + 1):
        for num_o in range(1, precompute_max_ops + 1): # Start from 1 op for meaningful frames
            # Ensure enumerate_dag_frames takes a list for allowed_arities
            frames = enumerate_dag_frames(
                num_inputs=num_i,
                num_intermediate_nodes=num_o,
                allowed_arities=list(arity_key_for_precompute) # Convert tuple to list for the function
            )
            config_key = (num_i, num_o, arity_key_for_precompute)
            precomputed_dag_frames_store[config_key].extend(frames)

            print(f"Precomputed {len(frames)} frames for config: {config_key}")

    print("DAG frame precomputation finished.")
    return precomputed_dag_frames_store

# Helper to ensure arity tuple is always sorted for consistent dict keys
def _get_arity_key(arities: List[int]) -> Tuple[int, ...]:
    return tuple(sorted(list(set(arities)))) # Use set to remove duplicates then sort

def generate_hybrid_individual_tasks(
    max_num_inputs: int,
    max_num_ops: int,
    operator_choices: dict,
    allowed_arities_for_dag_frame_sampling: List[int],
    timeout_time: float,
    sampling_budget: int,
    max_sampling_attempts_per_dag: int = 100,
    precompute_max_inputs: int = 4, # Max num_inputs for precomputation
    precompute_max_ops: int = 4,    # Max num_intermediate_nodes for precomputation
    precompute_allowed_arities: tuple = tuple(sorted([1, 2])), # Must be a tuple to be a dict key
):
    """
    Generator for HYBRID tasks. Uses precomputed frames if config matches,
    otherwise samples on-the-fly.
    """
    # Ensure precomputation is done once
    precomputed_dag_frames_store = precompute_dag_frames(
        precompute_max_inputs,
        precompute_max_ops,
        precompute_allowed_arities 
    )

    tasks_yielded_count = 0

    while tasks_yielded_count < sampling_budget:
        if time.time() > timeout_time:
            print(f"Timeout reached. Yielded {tasks_yielded_count}/{sampling_budget} tasks.")
            return

        # 1. Randomly sample configuration for the DAG frame
        num_inputs_for_frame = random.randint(1, max_num_inputs)
        target_num_ops = random.randint(1, max_num_ops)
        arity_sample = list(set([random.choice(allowed_arities_for_dag_frame_sampling) for _ in range(target_num_ops)])) # take a random arity_sample and see if it falls into the precomputed area. if so, use precomputed. otherwise, sample on the fly

        # --- Decide: Precomputed or On-the-fly Sampling ---
        current_config_key_for_lookup = (num_inputs_for_frame, target_num_ops, precompute_allowed_arities)

        dag_frame = None # Initialize dag_frame

        can_use_precomputed = False
        allowed_arities = set(precompute_allowed_arities)
        if all(elem in allowed_arities for elem in arity_sample):
            if current_config_key_for_lookup in precomputed_dag_frames_store: 
                if precomputed_dag_frames_store[current_config_key_for_lookup]:
                    can_use_precomputed = True

        if can_use_precomputed:
            # Use precomputed frame
            available_frames = precomputed_dag_frames_store[current_config_key_for_lookup]
            dag_frame = random.choice(available_frames).copy() # Important to copy if modifying
        else:
            # Fallback to on-the-fly sampling
            dag_frame = sample_valid_dag_frame(
                num_inputs=num_inputs_for_frame,
                initial_num_intermediate_nodes=target_num_ops,
                allowed_arities=allowed_arities_for_dag_frame_sampling, # Use the specified list
                max_attempts_per_sample=max_sampling_attempts_per_dag
            )

        if dag_frame is None:
            continue # Frame generation failed (either precomputed was empty by chance, or on-the-fly failed)

        intermediate_node_keys_ordered = sorted(
            [key for key in dag_frame.keys() if key.startswith('a_')],
            key=lambda name: int(name.split('_')[1])
        )

        if not intermediate_node_keys_ordered:
            continue # No actual operations in the frame

        # --- Input Variable Renaming Step (same as before) ---
        used_input_vars_original_names = set()
        for node_key in intermediate_node_keys_ordered:
            for parent_name in dag_frame[node_key]:
                if parent_name.startswith('x_'):
                    used_input_vars_original_names.add(parent_name)
        
        sorted_used_input_vars = sorted(
            list(used_input_vars_original_names),
            key=lambda name: int(name.split('_')[1])
        )
        num_actual_inputs_for_task = len(sorted_used_input_vars)

        input_remapping: Dict[str, str] = {
            original_name: f"x_{new_idx}"
            for new_idx, original_name in enumerate(sorted_used_input_vars)
        }

        remapped_dag_frame: Dict[str, List[str]] = {}
        for node_key in intermediate_node_keys_ordered:
            original_parents = dag_frame[node_key]
            remapped_parents = [input_remapping.get(p_name, p_name) for p_name in original_parents]
            remapped_dag_frame[node_key] = remapped_parents
        # --- End of Input Variable Renaming Step ---

        arity_list = [len(remapped_dag_frame[key]) for key in intermediate_node_keys_ordered]

        if not arity_list: # Should be caught by `if not intermediate_node_keys_ordered`
            continue

        # --- Select ONE random valid RMP instance (same as before) ---
        single_rmp_instance = []
        possible_to_instantiate = True
        for arity in arity_list:
            if arity not in operator_choices or not operator_choices[arity]:
                possible_to_instantiate = False; break
            single_rmp_instance.append(random.choice(operator_choices[arity]))

        if not possible_to_instantiate:
            continue

        tasks_yielded_count += 1
        yield (remapped_dag_frame, single_rmp_instance, num_actual_inputs_for_task, intermediate_node_keys_ordered)

    print(f"Sampling budget of {sampling_budget} tasks reached. " f"Total tasks yielded: {tasks_yielded_count}.")


def run_minimum_library_enumeration(max_num_inputs, max_num_ops, X, abstraction_library, primitive_library, timeout, sampling_policy, keep_unique_only=False, num_workers=1, add_alternatives=False, chunk_size=100, max_num_equivalency_classes=np.inf, sampling_budget=1000, max_sampling_attempts_per_dag=100, precompute_max_inputs=4, precompute_max_ops=4, precompute_allowed_arities=tuple(sorted([1, 2]))):
    operator_choices = get_operator_choices_from_library(abstraction_library)
    operator_arities = {operator["node_name"]: operator['arity'] for operator_name, operator in abstraction_library.items()} # Use .items()
    program_collection = {}
    prefix_set = set()  
    output_prefixes = defaultdict(set) 
    timeout_time = time.time() + timeout
    allowed_arities = sorted(list(operator_choices.keys()))

    # Initialize worker globals
    initargs = (X, primitive_library, abstraction_library, operator_arities)

    with multiprocessing.Pool(processes=num_workers, initializer=rmp_finer_worker_init, initargs=initargs) as pool:
        if sampling_policy == "exhaustive_enumeration":
            task_generator = generate_all_individual_tasks(
                max_num_inputs=max_num_inputs, 
                max_num_ops=max_num_ops, 
                operator_choices=operator_choices, 
                allowed_arities_for_dag_enum=allowed_arities, 
                timeout_time=timeout_time,
            )
        else:
            raise ValueError(f"Unknown sampling policy: {sampling_policy}")
        
        # Send tasks to workers
        results_iterator = pool.imap_unordered(execute_single_concrete_dag_wrapper, task_generator, chunksize=chunk_size)

        # Use a generic tqdm without total, or estimate if possible
        pbar = tqdm(desc=f"Evaluating DAGs ({num_workers} workers)")
        processed_tasks = 0
        try:
            for result in results_iterator:
                pbar.update(1)
                processed_tasks +=1
                if result is not None:
                    output_hash = result["output_hash"]
                    prefix_hash = result["prefix_hash"]
                    result_num_ops = int(result["num_ops"])

                    if output_hash not in program_collection:
                        # first program producing this output
                        program_collection[output_hash] = [result]
                        prefix_set.add(prefix_hash)
                        output_prefixes[output_hash].add(prefix_hash)

                    else:
                        if keep_unique_only:
                            # find current shortest ops for this output (safer than indexing 0)
                            current_shortest_ops = min(p["num_ops"] for p in program_collection[output_hash])

                            if result_num_ops < current_shortest_ops:
                                # remove old prefixes from tracking (they were replaced)
                                for old in program_collection[output_hash]:
                                    old_prefix = old["prefix_hash"]
                                    prefix_set.discard(old_prefix)
                                    output_prefixes[output_hash].discard(old_prefix)

                                program_collection[output_hash] = [result]
                                prefix_set.add(prefix_hash)
                                output_prefixes[output_hash].add(prefix_hash)

                            elif result_num_ops == current_shortest_ops:
                                if add_alternatives:
                                    # only append if this prefix is not already recorded
                                    if prefix_hash not in prefix_set:
                                        program_collection[output_hash].append(result)
                                        prefix_set.add(prefix_hash)
                                        output_prefixes[output_hash].add(prefix_hash)
                                # otherwise tie and we don't add

                            else:
                                # longer program than shortest: ignore
                                pass

                        else:
                            # KEEP ALL SYNTACTICALLY UNIQUE EXECUTABLE PROGRAMS
                            if prefix_hash not in prefix_set:
                                program_collection[output_hash].append(result)
                                prefix_set.add(prefix_hash)
                                output_prefixes[output_hash].add(prefix_hash)

                if time.time() > timeout_time:
                    logging.info("Timeout reached. Stopping result processing.")
                    pool.terminate() # Forcefully stop worker processes
                    break

                if processed_tasks >= sampling_budget:
                    logging.info("Sampling budget reached. Stopping result processing.")
                    pool.terminate() # Forcefully stop worker processes
                    break
                
                if len(program_collection) >= max_num_equivalency_classes:
                    logging.info(f"Reached maximum number of equivalency classes {max_num_equivalency_classes}. Stopping result processing.")
                    pool.terminate() # Forcefully stop worker processes
                    break

        except KeyboardInterrupt:
            logging.info("Keyboard interrupt received. Terminating pool.")
            pool.terminate()
            pool.join() # Wait for termination
            raise # Re-raise KeyboardInterrupt
        except Exception as e:
            logging.error(f"Error during result processing: {e}", exc_info=True)
            pool.terminate()
            pool.join()
            raise
        finally:
            pbar.close()
            logging.info(f"Processed {processed_tasks} tasks.")
            pool.close() # Not needed if terminate was called or context exits
            pool.join() # Ensure all worker processes have exited cleanly

    return program_collection

