import collections 

PRIMITIVE_LIBRARY = {
    'add': {'arity': 2, 'is_commutative': True},
    'mult': {'arity': 2, 'is_commutative': True},
    'sin': {'arity': 1, 'is_commutative': False},
    'cos': {'arity': 1, 'is_commutative': False}, 
    'exp': {'arity': 1, 'is_commutative': False},
    'log': {'arity': 1, 'is_commutative': False},
    'inv': {'arity': 1, 'is_commutative': False},
    'negative': {'arity': 1, 'is_commutative': False},
    'square': {'arity': 1, 'is_commutative': False},
    'sqrt': {'arity': 1, 'is_commutative': False},
}

COMMUTATIVE_OPS = {op for op, props in PRIMITIVE_LIBRARY.items() if props.get('is_commutative', False)}

MIN_ABSTRACTION_SIZE = 2

# --- Node Class for Arithmetic Trees ---
class Node:
    def __init__(self, value, children=None):
        """
        Initializes a Node.
        Args:
            value (str): The operator name, variable name, or constant value.
            children (list[Node], optional): A list of child Node objects. Defaults to [].
        """
        self.value = str(value) # Ensure value is a string
        self.children = children if children is not None else []

    def is_leaf(self):
        """Checks if the node is a leaf (has no children)."""
        return not self.children

    def __repr__(self, level=0, prefix="Root: "):
        """Provides a string representation for easy viewing of the tree structure."""
        ret = "\t" * level + prefix + repr(self.value) + "\n"
        for i, child in enumerate(self.children):
            ret += child.__repr__(level + 1, prefix=f"Child {i+1}: ")
        return ret

    def to_prefix_string(self, canonical=True):
        """
        Converts the Node (and its subtree) back to a prefix string.
        Args:
            canonical (bool): If True, children of commutative operators are sorted
                              based on their own canonical prefix string representation
                              to ensure a canonical form for the tree.
        Returns:
            str: The prefix string representation.
        """
        if self.is_leaf():
            return self.value

        child_strings = []
        for child in self.children:
            child_strings.append(child.to_prefix_string(canonical=canonical))

        if canonical and self.value in COMMUTATIVE_OPS:
            child_strings.sort() # Sort children's canonical strings

        return f"{self.value} {' '.join(child_strings)}"

    def clone(self):
        """Creates a deep copy of the node and its children."""
        cloned_children = [child.clone() for child in self.children]
        return Node(self.value, cloned_children)

    # For potential use in sets or as dictionary keys later, based on canonical form
    def __eq__(self, other):
        if not isinstance(other, Node):
            return NotImplemented
        return self.to_prefix_string(canonical=True) == other.to_prefix_string(canonical=True)

    def __hash__(self):
        return hash(self.to_prefix_string(canonical=True))

# --- Parser for Prefix Notation ---
def _parse_prefix_recursive(tokens_list, known_arities):
    """
    Recursive helper for parsing.
    Modifies tokens_list by popping consumed tokens.

    Args:
        tokens_list (list[str]): Mutable list of tokens.
        known_arities (dict): Maps operator/function names to their arity.
                              This should include primitives and any learned functions
                              if parsing strings that contain them.

    Returns:
        Node: The parsed Node object.
    """
    if not tokens_list:
        raise ValueError("Unexpected end of expression during parsing.")

    token = tokens_list.pop(0) # Consume the first token

    arity = 0
    if token in known_arities:
        arity = known_arities[token]
    # Else: it's a variable, constant, or an unknown symbol. Treated as a leaf (arity 0).

    children = []
    for _ in range(arity):
        # Each recursive call gets the potentially shorter tokens_list
        child_node = _parse_prefix_recursive(tokens_list, known_arities)
        children.append(child_node)

    return Node(token, children)

def string_to_tree(prefix_string, custom_arities=None):
    """
    Parses a prefix string into a Node tree.

    Args:
        prefix_string (str): The string in prefix notation.
        custom_arities (dict, optional): A dictionary mapping any custom function names
                                         (e.g., learned abstractions F0, F1) to their arities.
                                         Primitives' arities are taken from PRIMITIVE_LIBRARY.
    Returns:
        Node: The root of the parsed tree.
    """
    tokens = prefix_string.split()
    if not tokens:
        return None

    # Combine primitive arities with any custom arities
    all_known_arities = {op: props['arity'] for op, props in PRIMITIVE_LIBRARY.items()}
    if custom_arities:
        all_known_arities.update(custom_arities)
    
    # Make a mutable copy for the recursive parser
    tokens_list_mutable = list(tokens) 
    
    parsed_node = _parse_prefix_recursive(tokens_list_mutable, all_known_arities)

    if tokens_list_mutable: # If any tokens are left over
        raise ValueError(f"Extra tokens found after parsing '{prefix_string}': {tokens_list_mutable}")
        
    return parsed_node