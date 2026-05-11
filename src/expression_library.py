library = {
    "nodes": {
    # TERMINALS/ATOMS
    ## Variables
    0: {'node_id': 0, 'node_name': 'x_0', 'node_type': 'VARIABLE', 'children_types': []}, # node_ids in the library are GLOBAL NODE IDs
    1: {'node_id': 1, 'node_name': 'x_1', 'node_type': 'VARIABLE', 'children_types': []},
    2: {'node_id': 2, 'node_name': 'x_2', 'node_type': 'VARIABLE', 'children_types': []},
    3: {'node_id': 3, 'node_name': 'x_3', 'node_type': 'VARIABLE', 'children_types': []},
    4: {'node_id': 4, 'node_name': 'x_4', 'node_type': 'VARIABLE', 'children_types': []},
    5: {'node_id': 5, 'node_name': 'x_5', 'node_type': 'VARIABLE', 'children_types': []},
    6: {'node_id': 6, 'node_name': 'x_6', 'node_type': 'VARIABLE', 'children_types': []},
    7: {'node_id': 7, 'node_name': 'x_7', 'node_type': 'VARIABLE', 'children_types': []},
    8: {'node_id': 8, 'node_name': 'x_8', 'node_type': 'VARIABLE', 'children_types': []},
    9: {'node_id': 9, 'node_name': 'x_9', 'node_type': 'VARIABLE', 'children_types': []},
    ## Constants
    10: {'node_id': 10, 'node_name': 'c_0', 'node_type': 'CONSTANT', 'children_types': []},
    # PATTERNS
    ## NONTERMINALS
    ### Instructions/Operations/Operators
    11: {'node_id': 11, 'node_name': 'add', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr'), ('VARIABLE', 'CONSTANT', 'expr')]},
    12: {'node_id': 12, 'node_name': 'mult', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr'), ('VARIABLE', 'CONSTANT', 'expr')]},
    13: {'node_id': 13, 'node_name': 'sin', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    14: {'node_id': 14, 'node_name': 'cos', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    15: {'node_id': 15, 'node_name': 'log', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    16: {'node_id': 16, 'node_name': 'exp', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    17: {'node_id': 17, 'node_name': 'inv', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    18: {'node_id': 18, 'node_name': 'negative', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    19: {'node_id': 19, 'node_name': 'square', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    20: {'node_id': 20, 'node_name': 'sqrt', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    ## CONCEPTS
    },
    "terminals": {
        # TERMINALS/ATOMS
        ## Variables
        0: {'node_id': 0, 'node_name': 'x_0', 'node_type': 'VARIABLE', 'children_types': []}, # node_ids in the library are GLOBAL NODE IDs
        1: {'node_id': 1, 'node_name': 'x_1', 'node_type': 'VARIABLE', 'children_types': []},
        2: {'node_id': 2, 'node_name': 'x_2', 'node_type': 'VARIABLE', 'children_types': []},
        3: {'node_id': 3, 'node_name': 'x_3', 'node_type': 'VARIABLE', 'children_types': []},
        4: {'node_id': 4, 'node_name': 'x_4', 'node_type': 'VARIABLE', 'children_types': []},
        5: {'node_id': 5, 'node_name': 'x_5', 'node_type': 'VARIABLE', 'children_types': []},
        6: {'node_id': 6, 'node_name': 'x_6', 'node_type': 'VARIABLE', 'children_types': []},
        7: {'node_id': 7, 'node_name': 'x_7', 'node_type': 'VARIABLE', 'children_types': []},
        8: {'node_id': 8, 'node_name': 'x_8', 'node_type': 'VARIABLE', 'children_types': []},
        9: {'node_id': 9, 'node_name': 'x_9', 'node_type': 'VARIABLE', 'children_types': []},
        ## Constants
        10: {'node_id': 10, 'node_name': 'c_0', 'node_type': 'CONSTANT', 'children_types': []},
    }, 
    "patterns": {
        # PATTERNS
    }, 
    "nonterminals": {
        # NONTERMINALS
        ## Instructions/Operations/Operators
        11: {'node_id': 11, 'node_name': 'add', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr'), ('VARIABLE', 'CONSTANT', 'expr')]},
        12: {'node_id': 12, 'node_name': 'mult', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr'), ('VARIABLE', 'CONSTANT', 'expr')]},
        13: {'node_id': 13, 'node_name': 'sin', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        14: {'node_id': 14, 'node_name': 'cos', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        15: {'node_id': 15, 'node_name': 'log', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        16: {'node_id': 16, 'node_name': 'exp', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        17: {'node_id': 17, 'node_name': 'inv', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        18: {'node_id': 18, 'node_name': 'negative', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        19: {'node_id': 19, 'node_name': 'square', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
        20: {'node_id': 20, 'node_name': 'sqrt', 'node_type': 'expr', 'children_types': [('VARIABLE', 'CONSTANT', 'expr')]},
    },
    "concepts": {
        # CONCEPTS
        ## here higher order concepts will be placed
    }
}