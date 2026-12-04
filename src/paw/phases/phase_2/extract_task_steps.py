import json
import os
import networkx as nx
import matplotlib.pyplot as plt

# File paths
input_file = "outputs/predicate_labels.json"
output_file = "outputs/ordered_task_steps.json"
# graph_output = "outputs/task_dependency_graph.png"

def extract_nested_value(data, keys, default=None):
    """Recursively extracts values from nested JSON structures."""
    for key in keys:
        if isinstance(data, dict) and key in data:
            data = data[key]
        else:
            return default
    return data if isinstance(data, (str, list, dict)) else default

def extract_ordered_steps():
    """Extracts ordered task steps from predicate labels and visualizes dependencies."""
    if not os.path.exists(input_file):
        print("[ERROR] Missing predicate_labels.json. Run `generate_predicate_labels.py` first.")
        return

    with open(input_file, "r") as f:
        predicate_labels = json.load(f)

    ordered_steps = []
    dependency_graph = nx.DiGraph()

    for obj, data in predicate_labels.items():
        if not isinstance(data, dict):
            continue  # Skip invalid entries

        # Extract action from different possible keys
        action = extract_nested_value(data, ["action"]) or \
                 extract_nested_value(data, ["Action"]) or \
                 extract_nested_value(data, ["action_associated_with_object"]) or \
                 extract_nested_value(data, ["1. Action", "Associated with Kettle"]) or \
                 extract_nested_value(data, ["role_of_water", "action"]) or \
                 extract_nested_value(data, ["RoleOfSink", "Action"]) or "none"

        if isinstance(action, list):  # Convert list actions to string format
            action = ", ".join(action)

        action = str(action).strip().lower()

        # Remove irrelevant actions
        if action in ["none", "not applicable", "not involved", "null", "no action"]:
            continue  # Skip irrelevant objects

        # Extract preconditions, effects, and partial-order constraints
        preconditions = extract_nested_value(data, ["preconditions"], [])
        effects = extract_nested_value(data, ["effects"], [])
        partial_order = extract_nested_value(data, ["partial-order constraints"], {})

        # Handle case where `partial_order` is mistakenly a string
        if isinstance(partial_order, str):
            print(f"[WARNING] Expected dict but found string in 'partial-order constraints' for {obj}. Skipping constraints.")
            partial_order = {}

        # Try additional nested structures
        preconditions = preconditions or extract_nested_value(data, ["2. Preconditions", "Before Action"], [])
        effects = effects or extract_nested_value(data, ["3. Effects", "After Action"], [])
        partial_order = partial_order or extract_nested_value(data, ["4. Partial-order Constraints"], {})

        preceding = partial_order.get("before", []) or partial_order.get("Preceding Actions", []) or []
        following = partial_order.get("after", []) or partial_order.get("Following Actions", []) or []

        # Save only relevant steps
        ordered_steps.append({
            "object": obj,
            "action": action.capitalize(),
            "preconditions": preconditions if isinstance(preconditions, list) else [preconditions],
            "effects": effects if isinstance(effects, list) else [effects],
            "preceding_actions": preceding if isinstance(preceding, list) else [preceding],
            "following_actions": following if isinstance(following, list) else [following]
        })

        # Add to dependency graph
        dependency_graph.add_node(action)
        for pred in preceding:
            dependency_graph.add_edge(pred, action)
        for foll in following:
            dependency_graph.add_edge(action, foll)

    # Ensure we save only relevant tasks
    if not ordered_steps:
        print("[WARNING] No relevant task steps found! Check `predicate_labels.json`.")

    with open(output_file, "w") as f:
        json.dump(ordered_steps, f, indent=4)

    print(f"[INFO] Ordered task steps saved to {output_file}")

    # Visualize the dependency graph
    # plt.figure(figsize=(10, 6))
    # nx.draw_networkx(dependency_graph, with_labels=True, node_color='lightblue', edge_color='gray', node_size=3000, font_size=10)
    # plt.title("Task Dependency Graph")
    # plt.savefig(graph_output)
    # plt.close()
    # print(f"[INFO] Task dependency graph saved to {graph_output}")

if __name__ == "__main__":
    extract_ordered_steps()
