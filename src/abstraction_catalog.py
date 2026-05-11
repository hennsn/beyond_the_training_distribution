import collections 
import math 

import xxhash 

from src.tree import Node, string_to_tree, PRIMITIVE_LIBRARY, COMMUTATIVE_OPS, MIN_ABSTRACTION_SIZE


# --- Step 4 Code: Generalization - Helper Functions ---
def hash_subtree(subtree_str):
    #return xxhash.xxh64(subtree_str.encode()).intdigest() # intdigest is faster
    return xxhash.xxh64(subtree_str.encode()).hexdigest()

def get_tree_properties(node: Node):
        """
        Recursively processes a node to calculate its properties (id, strings, size, children).
        Does NOT add to any global catalog itself.
        Returns a dictionary of properties for the tree rooted at `node`.
        """
        # --- Leaf Node Case ---
        if node.is_leaf():
            leaf_value = node.value
            rel_string_for_id_calc = leaf_value
            abs_string_representation = leaf_value
            subtree_id_for_leaf = hash_subtree(rel_string_for_id_calc)

            node_type = 'UNKNOWN_LEAF'
            if node.value in PRIMITIVE_LIBRARY:
                 node_type = PRIMITIVE_LIBRARY[node.value].get('node_type', 'PRIMITIVE_LEAF')
            elif node.value.startswith('x_'):
                node_type = 'VARIABLE'
            elif node.value.startswith('c_'):
                node_type = 'CONSTANT'
            else:
                try:
                    float(node.value)
                    node_type = 'CONSTANT'
                except ValueError:
                    pass

            return {
                'subtree_id': subtree_id_for_leaf, # This is the ID of this leaf *as a subtree*
                'node_name': leaf_value,
                'node_type': node_type,
                'children_info': [],
                'abs_string': abs_string_representation,
                'rel_string_for_id': rel_string_for_id_calc,
                'subtree_size': 1,
            }

        # --- Non-Leaf (Operator) Node Case ---
        op_name = node.value
        
        processed_children_properties = []
        current_subtree_size = 1

        for child_node in node.children:
            child_properties = get_tree_properties(child_node)
            processed_children_properties.append(child_properties)
            current_subtree_size += child_properties['subtree_size']

        is_commutative = op_name in COMMUTATIVE_OPS
        if is_commutative:
            processed_children_properties.sort(key=lambda props: props['subtree_id'])

        rel_string_parts = [op_name]
        abs_string_parts = [op_name]
        children_info_list_for_entry = []

        for child_props in processed_children_properties:
            rel_string_parts.append(f"#{child_props['subtree_id']}") # Use the child's unique ID
            abs_string_parts.append(child_props['abs_string'])
            children_info_list_for_entry.append({
                'id': child_props['subtree_id'],
                'node_type': child_props['node_type']
            })
            
        final_rel_string_for_id = "".join(rel_string_parts)
        final_abs_string = f"{op_name} {' '.join(abs_string_parts[1:])}" if len(abs_string_parts) > 1 else op_name

        current_subtree_id = hash_subtree(final_rel_string_for_id)

        node_type = PRIMITIVE_LIBRARY.get(op_name, {}).get('node_type', 'OPERATOR')

        return {
            'subtree_id': current_subtree_id, # This is the ID of the tree rooted at current `node`
            'node_name': op_name,
            'node_type': node_type,
            'children_info': children_info_list_for_entry,
            'abs_string': final_abs_string,
            'rel_string_for_id': final_rel_string_for_id,
            'subtree_size': current_subtree_size,
        }

def generalize_variables_in_subtree_with_var_mapping(subtree_root_node: Node) -> Node:
    var_map = {} 
    placeholder_counter = 0
    def _generalize_recursive(current_original_node: Node) -> Node:
        nonlocal placeholder_counter 
        if current_original_node.is_leaf():
            if current_original_node.value.startswith('x_'):
                if current_original_node.value not in var_map:
                    var_map[current_original_node.value] = f"V_{placeholder_counter}"
                    placeholder_counter += 1
                return Node(var_map[current_original_node.value]) 
            else:
                return Node(current_original_node.value) 
        else:
            generalized_children = [_generalize_recursive(child) for child in current_original_node.children]
            return Node(current_original_node.value, generalized_children)
    return _generalize_recursive(subtree_root_node), var_map

def count_nodes_in_tree(node_root: Node) -> int:
    if not node_root: return 0
    count = 1
    for child in node_root.children:
        count += count_nodes_in_tree(child)
    return count

def extract_parameters_from_generalized_node(generalized_node_body: Node) -> list:
    params = set()
    queue = collections.deque([generalized_node_body])
    while queue:
        current_node = queue.popleft()
        if current_node.is_leaf() and current_node.value.startswith('V_'):
            if len(current_node.value) > 2 and current_node.value[2:].isdigit():
                params.add(current_node.value)
        for child in current_node.children: queue.append(child)
    if not params: return []
    return sorted(list(params), key=lambda p: int(p[2:]))

def generalize_variables_in_subtree(subtree_root_node: Node) -> Node: # From Step 4 Helpers
    var_map = {}; placeholder_counter = 0
    def _generalize_recursive(node: Node) -> Node:
        nonlocal placeholder_counter
        if node.is_leaf():
            if node.value.startswith('x_'): # Simple var check
                if node.value not in var_map:
                    var_map[node.value] = f"V_{placeholder_counter}"; placeholder_counter += 1
                return Node(var_map[node.value])
            return Node(node.value) # Constants or F_i names treated as leaves by this func
        else: # Could be primitive op or F_i call if `node` is from a rephrased tree
            return Node(node.value, [_generalize_recursive(child) for child in node.children])
    return _generalize_recursive(subtree_root_node)

def generate_candidate_abstractions(subtree_catalog_dict):
    candidate_generalized_patterns = collections.defaultdict(
        lambda: {'total_frequency': 0, 'size': 0, 'representative_node': None}
    )
    for csc_id, csc_entry in subtree_catalog_dict.items():
        try:
            concrete_subtree_node = string_to_tree(csc_entry['abs_string']) # Assumes string_to_tree is defined
        except ValueError:
            continue
        generalized_node = generalize_variables_in_subtree(concrete_subtree_node)
        size_of_generalized_pattern = count_nodes_in_tree(generalized_node)
        if size_of_generalized_pattern < MIN_ABSTRACTION_SIZE:
            continue
        canonical_generalized_string = generalized_node.to_prefix_string(canonical=True)
        candidate_generalized_patterns[canonical_generalized_string]['total_frequency'] += csc_entry['subtree_count']
        if candidate_generalized_patterns[canonical_generalized_string]['representative_node'] is None:
            candidate_generalized_patterns[canonical_generalized_string]['size'] = size_of_generalized_pattern
            candidate_generalized_patterns[canonical_generalized_string]['representative_node'] = generalized_node
    return candidate_generalized_patterns


def get_bindings_if_generalized_pattern_matches_concrete(concrete_node, generalized_pattern_node, formal_params_of_pattern):
    def _match_recursive_internal(current_concrete_node, current_pattern_node, current_bindings):
        if current_pattern_node.is_leaf() and current_pattern_node.value in formal_params_of_pattern:
            placeholder_name = current_pattern_node.value
            if placeholder_name in current_bindings:
                return current_bindings.copy() if current_bindings[placeholder_name].to_prefix_string() == current_concrete_node.to_prefix_string() else None
            else:
                new_bindings = current_bindings.copy()
                new_bindings[placeholder_name] = current_concrete_node
                return new_bindings
        if current_concrete_node.value != current_pattern_node.value: return None
        if len(current_concrete_node.children) != len(current_pattern_node.children): return None
        if current_concrete_node.is_leaf() != current_pattern_node.is_leaf(): return None
        if current_concrete_node.is_leaf() and current_pattern_node.is_leaf(): return current_bindings.copy()

        if current_concrete_node.value in COMMUTATIVE_OPS and len(current_concrete_node.children) == 2:
            bindings_p1 = current_bindings.copy()
            res_c0p0 = _match_recursive_internal(current_concrete_node.children[0], current_pattern_node.children[0], bindings_p1)
            if res_c0p0 is not None:
                res_c1p1 = _match_recursive_internal(current_concrete_node.children[1], current_pattern_node.children[1], res_c0p0)
                if res_c1p1 is not None: return res_c1p1
            bindings_p2 = current_bindings.copy()
            res_c0p1 = _match_recursive_internal(current_concrete_node.children[0], current_pattern_node.children[1], bindings_p2)
            if res_c0p1 is not None:
                res_c1p0 = _match_recursive_internal(current_concrete_node.children[1], current_pattern_node.children[0], res_c0p1)
                if res_c1p0 is not None: return res_c1p0
            return None
        else:
            current_bindings_for_children = current_bindings.copy()
            for i in range(len(current_concrete_node.children)):
                child_match_bindings = _match_recursive_internal(current_concrete_node.children[i], current_pattern_node.children[i], current_bindings_for_children)
                if child_match_bindings is None: return None
                current_bindings_for_children = child_match_bindings
            return current_bindings_for_children
    
    final_bindings = _match_recursive_internal(concrete_node, generalized_pattern_node, {})
    if final_bindings is not None:
        for p_name in formal_params_of_pattern:
            if p_name not in final_bindings: return None 
        return final_bindings
    return None

def rephrase_tree_with_lac(
    input_tree_node: Node, 
    learned_abs_catalog: dict 
    ):
    """
    Recursively rephrases a tree using abstractions from the learned_abs_catalog.
    Employs a bottom-up (post-order) replacement strategy.
    Tries to find the 'largest' (by definition size) matching abstraction.
    """
    # --- Recursive Helper ---
    def _rephrase_recursive(current_node_to_rephrase: Node):
        if current_node_to_rephrase.is_leaf():
            return current_node_to_rephrase.clone()

        rephrased_children = [_rephrase_recursive(child) for child in current_node_to_rephrase.children]
        node_with_rephrased_children = Node(current_node_to_rephrase.value, rephrased_children)
        
        # Sort library items by definition_size descending to prefer larger matches.
        sorted_lac_items = sorted(
            learned_abs_catalog.values(),
            key=lambda item: item.get('definition_size', 0), 
            reverse=True
        )

        for lib_item in sorted_lac_items:
            pattern_node = lib_item['body_node_generalized']
            formal_params = lib_item['params'] # e.g., ['V0', 'V1']
            
            bindings = get_bindings_if_generalized_pattern_matches_concrete(
                node_with_rephrased_children,
                pattern_node,                
                formal_params                
            )

            if bindings is not None:
                call_arguments = []
                valid_binding = True
                for p_name in formal_params: # Ensure correct order of arguments
                    if p_name in bindings:
                        # The bound nodes in `bindings` are already rephrased subtrees.
                        # They were results from recursive calls to _rephrase_recursive,
                        # or clones of leaves. We want to use these directly.
                        call_arguments.append(bindings[p_name]) 
                    else:
                        valid_binding = False; break 
                
                if valid_binding:
                    #return Node(lib_item['name'], call_arguments) # Return new F_i call node
                    return Node(lib_item['node_name'], call_arguments) # Return new F_i call node
        
        return node_with_rephrased_children # No match, return node with (rephrased) children

    # Start rephrasing from a clone of the root of the input tree
    return _rephrase_recursive(input_tree_node.clone())

def substitute_parameters_in_body(body_template_node: Node, 
                                  formal_params: list, 
                                  actual_arg_nodes: list 
                                 ) -> Node:
    param_to_arg_map = {formal_params[i]: actual_arg_nodes[i] for i in range(len(formal_params))}
    def _substitute_recursive(template_part_node: Node) -> Node:
        if template_part_node.is_leaf():
            if template_part_node.value in param_to_arg_map:
                return param_to_arg_map[template_part_node.value].clone()
            else:
                return template_part_node.clone()
        else:
            substituted_children = [_substitute_recursive(child) for child in template_part_node.children]
            return Node(template_part_node.value, substituted_children)
    return _substitute_recursive(body_template_node)

def expand_tree_to_primitives(
    input_node: Node, 
    learned_abs_catalog: dict, 
    primitive_library_info: dict, # For identifying primitives
    _recursion_depth=0 
    ) -> Node:
    MAX_EXPANSION_DEPTH = 50 
    if _recursion_depth > MAX_EXPANSION_DEPTH:
        # print(f"Warning: Max expansion depth reached for node {input_node.value}. Returning as is.")
        return input_node.clone() 

    operator_name = input_node.value

    # --- Order of checks is important ---

    # 1. Is it a learned abstraction (F_i)? This includes 0-arity ones.
    if operator_name in learned_abs_catalog:
        lib_item = learned_abs_catalog[operator_name]
        body_template_generalized = lib_item['body_node_generalized'] # This body uses V_i
        formal_params = lib_item['params'] # e.g., ['V0', 'V1']

        if len(input_node.children) != len(formal_params):
            raise ValueError(f"Arity mismatch for abstraction '{operator_name}'. Expected {len(formal_params)}, got {len(input_node.children)}.")

        # Expand the actual arguments passed to this F_i call first
        expanded_actual_args = [
            expand_tree_to_primitives(arg_node, learned_abs_catalog, primitive_library_info, _recursion_depth + 1)
            for arg_node in input_node.children
        ]
        
        # Substitute these fully expanded arguments into a clone of the F_i's generalized body
        # The body_template_generalized itself might contain calls to other F_j or primitives
        instantiated_body_tree = substitute_parameters_in_body(
            body_template_generalized.clone(), # Use a clone of the body for substitution
            formal_params,
            expanded_actual_args
        )
        
        # The instantiated body now has concrete (but potentially F_j containing) arguments
        # where V_i placeholders were. This instantiated body must now be fully expanded itself.
        return expand_tree_to_primitives(instantiated_body_tree, learned_abs_catalog, primitive_library_info, _recursion_depth + 1)

    # 2. Is it a primitive operator?
    elif operator_name in primitive_library_info:
        expanded_children = [
            expand_tree_to_primitives(child, learned_abs_catalog, primitive_library_info, _recursion_depth + 1)
            for child in input_node.children
        ]
        return Node(operator_name, expanded_children)

    # 3. If it's not a known abstraction and not a known primitive, assume it's a leaf terminal (variable/constant).
    elif input_node.is_leaf():
        return input_node.clone()

    else:
        # Fallback for unknown operator: treat as primitive (expand children) or raise error
        # print(f"Warning: Unknown operator '{operator_name}' during expansion. Expanding children only.")
        expanded_children = [
            expand_tree_to_primitives(child, learned_abs_catalog, primitive_library_info, _recursion_depth + 1)
            for child in input_node.children
        ]
        return Node(operator_name, expanded_children)

def mine_hierarchical_candidates(
    concrete_subtree_catalog: dict, # CSC
    current_learned_abs_catalog: dict, # LAC
    # primitive_library_info is implicitly used by string_to_tree & rephrase
    known_f_arities_for_parser: dict, # Needed by string_to_tree if abs_strings contain F_i
    huffman_library_map: dict, 
    total_subtree_cts: int = None
    ):
    """
    Mines candidate generalized abstractions by:
    1. Iterating through concrete subtrees in CSC.
    2. For UNCOVERED concrete subtrees:
       a. Rephrasing them using the current_learned_abs_catalog (to introduce F_i calls).
       b. Generalizing variables in the rephrased tree.
    3. Aggregating frequencies of these hierarchically generalized patterns.
    """
    candidate_generalized_patterns = collections.defaultdict(
        lambda: {'total_frequency': 0, 'size': 0, 'representative_node': None, 'source_csc_ids': set()}
    )

    print(f"  Mining from {len(concrete_subtree_catalog)} unique concrete subtrees in CSC.")
    processed_csc_count = 0
    #total_subtree_cts = 0
    
    for subtree_hash, subtree_obj in concrete_subtree_catalog.items():
        #total_subtree_cts += subtree_obj['subtree_count']
        
        # Only consider concrete subtrees that are not yet fully explained/covered at their root
        if subtree_obj.get('covered_by_abstraction_name') is not None:
            continue

        # check if all children are covered by abstractions 
        all_children_covered = True
        for child_obj in subtree_obj['children_info']:
            if concrete_subtree_catalog[child_obj['node_id']]['covered_by_abstraction_name'] is None:
                all_children_covered = False
                break

        if not all_children_covered:
            continue
    
        processed_csc_count += 1
        # 1. Reconstruct concrete node from subtree_obj['abs_string']
        try:
            concrete_node = string_to_tree(subtree_obj['abs_string']) 
        except ValueError:
            print(f"Warning (Hierarchical Miner): Skipping CSC entry {subtree_hash[:8]} due to parsing error of abs_string: {subtree_obj['abs_string']}")
            continue

        # 2. Rephrase this concrete_node using the current_learned_abs_catalog
        rephrased_node = rephrase_tree_with_lac(concrete_node, current_learned_abs_catalog)
        
        # 3. Generalize variables in the rephrased_node.
        generalized_hierarchical_node = generalize_variables_in_subtree(rephrased_node)
        canonical_hierarchical_string = generalized_hierarchical_node.to_prefix_string(canonical=True)
        
        # Accumulate frequency from the original subtree_obj's count
        candidate_generalized_patterns[canonical_hierarchical_string]['total_frequency'] += subtree_obj['subtree_count']
        candidate_generalized_patterns[canonical_hierarchical_string]['source_csc_ids'].add(subtree_hash)
        candidate_generalized_patterns[canonical_hierarchical_string]['canonical_hierarchical_string'] = canonical_hierarchical_string

        if candidate_generalized_patterns[canonical_hierarchical_string]['representative_node'] is None:
            candidate_generalized_patterns[canonical_hierarchical_string]['representative_node'] = generalized_hierarchical_node

        # add instance into the generalized pattern
        if 'instance_list' not in candidate_generalized_patterns[canonical_hierarchical_string]:
            candidate_generalized_patterns[canonical_hierarchical_string]['instance_list'] = [subtree_obj]
        else:
            candidate_generalized_patterns[canonical_hierarchical_string]['instance_list'].append(subtree_obj)
    
    for key, generalized_subtree_obj in candidate_generalized_patterns.items():
        # 4. Compute cost/compression gain

        # cost before
        lib_cost_before = 0
        data_cost_before = 0

        for subtree_obj in generalized_subtree_obj['instance_list']:
            curr_data_cost_before = 0

            # compute cost of the root of this instance
            node_name = subtree_obj['node_name']
            node_name_hash = hash_subtree(node_name)
            node_cost_before = huffman_library_map[node_name_hash]['subtree_size_in_bits']
            curr_data_cost_before += node_cost_before 

            # compute cost of the children of this instance
            for child_obj in subtree_obj['children_info']: 
                child_cost_before = concrete_subtree_catalog[child_obj["node_id"]]['subtree_size_in_bits']
                curr_data_cost_before += child_cost_before
            curr_data_cost_before *= subtree_obj['subtree_count']

            # add the cost of this subtree to the generalized pattern's data cost
            data_cost_before += curr_data_cost_before

        total_cost_before = lib_cost_before + data_cost_before

        # cost after
        lib_cost_after = -math.log2(generalized_subtree_obj['total_frequency']/total_subtree_cts)
        data_cost_after = lib_cost_after * generalized_subtree_obj['total_frequency']
        total_cost_after = lib_cost_after + data_cost_after

        # compute potential compression gain
        total_lib_cost = lib_cost_after - lib_cost_before
        total_data_cost = data_cost_after - data_cost_before
        net_cost = total_cost_after - total_cost_before
        compression_gain = total_lib_cost + total_data_cost

        candidate_generalized_patterns[key]['compression_gain'] = compression_gain
        candidate_generalized_patterns[key]['delta_lib_cost'] = total_lib_cost
        candidate_generalized_patterns[key]['delta_data_cost'] = total_data_cost

    print(f"  Processed {processed_csc_count} uncovered concrete subtrees for hierarchical candidates.")
    return candidate_generalized_patterns


def add_program_to_abstraction_library(abstraction_library, primitive_library, operator_arities, program_counter, program):
    """
    Adds a program to the abstraction library.
    """
    # parse program to tree
    root_node = string_to_tree(program, custom_arities=operator_arities)

    # rephrase tree with functions from abstraction_library
    rephrased_node = rephrase_tree_with_lac(root_node, abstraction_library) 

    # generalize variables in the rephrased_node 
    generalized_hierarchical_node = generalize_variables_in_subtree(rephrased_node)
    canonical_hierarchical_string = generalized_hierarchical_node.to_prefix_string(canonical=True)

    # extract parameters from generalized node
    params = extract_parameters_from_generalized_node(generalized_hierarchical_node)

    node_name = f"F{program_counter}"

    # get the primitive expansion of the body 
    expanded_tree_root = expand_tree_to_primitives(generalized_hierarchical_node, abstraction_library, primitive_library)
    abs_string = expanded_tree_root.to_prefix_string(canonical=True)

    # get the relative string of this generalized node 
    rel_string = generalized_hierarchical_node.to_prefix_string(canonical=True)

    # get node_id by parsing the node 
    full_tree_properties = get_tree_properties(expanded_tree_root)
    node_id = full_tree_properties['subtree_id'] # The ID of the full tree

    lib_function = {
        "node_id": node_id, 
        "node_name": node_name, 
        "arity": len(params), 
        "params": params,
        "rel_string": rel_string, 
        "abs_string": abs_string,
        "body_node_generalized": generalized_hierarchical_node,
        "body_generalized_canonical_string": canonical_hierarchical_string,
        #"instances_covered_csc_ids": item_data['instances_covered_csc_ids'],
    }

    abstraction_library[node_name] = lib_function

    return abstraction_library


def build_simple_abstraction_library(collection_of_program_strings, subtree_catalog, primitive_library_info):
    """
    Builds a simple lookup catalog of generalized subtrees WITHOUT internal references just for quick expansion of higher order trees into primitives. 
    """
    abstraction_library = {}
    library_name_counter = 0

    if subtree_catalog is None: 
        if collection_of_program_strings is None:
            raise ValueError("collection_of_program_strings is None. Must be provided.")

        # turn trees into subtree catalog 
        parsed_initial_dataset_nodes = [string_to_tree(s) for s in collection_of_program_strings if string_to_tree(s)]
        subtree_catalog = convert_tree_dataset_to_subtree_catalog(parsed_initial_dataset_nodes)
        print(f"subtree_catalog initialized with {len(subtree_catalog)} unique concrete primitive subtrees.")

    # turn subtree catalog into a simple abstraction catalog (without internal references and optimizations/rewrites)
    subtree_id_to_lib_func_map = {}
    generalized_subtree_id_to_lib_func_map = {}
    for subtree_id, subtree_obj in subtree_catalog.items():
        func_name = f"F{library_name_counter}"
        library_name_counter += 1

        # turn subtree object into a tree object
        subtree_root_node = string_to_tree(subtree_obj['prefix_notation']) #string_to_tree(subtree_obj['abs_string']) 
                    
        # generalize variables in the subtree
        generalized_root_node, var_map = generalize_variables_in_subtree_with_var_mapping(subtree_root_node)
        generalized_prefix_notation = generalized_root_node.to_prefix_string(canonical=True)

        # get the primitive expansion of the body 
        abs_string = generalized_prefix_notation

        # get the relative string of this generalized node 
        rel_string = abs_string

        # get node_id by parsing the node 
        full_tree_properties = get_tree_properties(generalized_root_node)
        generalized_subtree_id = full_tree_properties['subtree_id'] # The ID of the full , generalized tree

        # get the params
        params = extract_parameters_from_generalized_node(generalized_root_node)

        # check if generalized subtree already exists in the abstraction library for this subtree_id/has this subtree already been generalized? 
        if generalized_subtree_id in generalized_subtree_id_to_lib_func_map:
            # subtree already exists -> update existing library function by adding this instance into the instances_covered_csc_ids
            func_name = generalized_subtree_id_to_lib_func_map[generalized_subtree_id]
            lib_function = abstraction_library[func_name]
            lib_function['instances_covered_csc_ids'].add(subtree_id)
            abstraction_library[func_name] = lib_function
        else:
            # lib func for generalized subtree does not exist -> add to abstraction library
            lib_function = {
                "node_id": generalized_subtree_id, 
                "node_name": func_name, 
                "arity": len(params), 
                "params": params,
                "rel_string": rel_string, 
                "abs_string": abs_string,
                "body_node_generalized": generalized_root_node,
                "body_generalized_canonical_string": generalized_prefix_notation,
                "instances_covered_csc_ids": set([subtree_id]),
            }

            abstraction_library[func_name] = lib_function
            generalized_subtree_id_to_lib_func_map = func_name 
            subtree_id_to_lib_func_map[subtree_id] = {
                "func_name": func_name,
                "var_map": var_map
            }

    return abstraction_library, subtree_id_to_lib_func_map