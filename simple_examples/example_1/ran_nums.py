from typing import TypedDict
import random
from langgraph.graph import StateGraph, END

# Define the state
class NumberState(TypedDict):
    number: int

def node_1_add_random(state: NumberState) -> NumberState:
    """Node 1: Add a random positive integer to the number."""
    print(f"🔢 NODE 1 - Adding random number...")
    print(f"   Input number: {state['number']}")
    
    # Generate random positive integer (1-10 for simplicity)
    random_num = random.randint(1, 10)
    print(f"   Random number generated: {random_num}")
    
    # Add random number to current number
    new_number = state['number'] + random_num
    print(f"   Result: {state['number']} + {random_num} = {new_number}")
    
    # Update state
    state['number'] = new_number
    print(f"✅ NODE 1 OUTPUT: {state['number']}")
    return state

def node_2_print_odd(state: NumberState) -> NumberState:
    """Node 2: Print that the number is odd."""
    print(f"\n🔸 NODE 2 - Processing odd number...")
    print(f"   This number is ODD: {state['number']}")
    print(f"✅ NODE 2 OUTPUT: Number {state['number']} is odd")
    return state

def node_3_print_even(state: NumberState) -> NumberState:
    """Node 3: Print that the number is even."""
    print(f"\n🔹 NODE 3 - Processing even number...")
    print(f"   This number is EVEN: {state['number']}")
    print(f"✅ NODE 3 OUTPUT: Number {state['number']} is even")
    return state

def route_after_node1(state: NumberState) -> str:
    """Router: Decide whether to go to node 2 (odd) or node 3 (even)."""
    number = state['number']
    print(f"\n🔄 ROUTER - Checking if {number} is odd or even...")
    
    if number % 2 == 1:  # Odd
        print(f"   {number} is ODD → going to Node 2")
        return "node_2"
    else:  # Even
        print(f"   {number} is EVEN → going to Node 3")
        return "node_3"

def build_graph():
    """Build the LangGraph with 3 nodes and conditional routing."""
    print("🏗️  Building LangGraph...")
    
    # Create the graph
    graph = StateGraph(NumberState)
    
    # Add nodes
    graph.add_node("node_1", node_1_add_random)
    graph.add_node("node_2", node_2_print_odd)
    graph.add_node("node_3", node_3_print_even)
    
    # Set entry point
    graph.set_entry_point("node_1")
    
    # Add conditional edge from node_1
    graph.add_conditional_edges(
        "node_1",
        route_after_node1,
        {
            "node_2": "node_2",
            "node_3": "node_3"
        }
    )
    
    # Add edges to END
    graph.add_edge("node_2", END)
    graph.add_edge("node_3", END)
    
    return graph.compile()

def main():
    """Run the simple LangGraph example."""
    print("=" * 60)
    print("🎯 SIMPLE LANGGRAPH EXAMPLE: Random Number Addition")
    print("=" * 60)
    print("Flow: Node 1 (add random) → Router → Node 2 (odd) or Node 3 (even)")
    print()
    
    # Build the graph
    app = build_graph()
    
    # Test with different starting numbers
    test_numbers = [5, 10, 15, 20]
    
    for i, start_num in enumerate(test_numbers, 1):
        print(f"\n{'='*20} TEST {i} {'='*20}")
        print(f"Starting with number: {start_num}")
        print("-" * 50)
        
        # Run the graph
        initial_state = {"number": start_num}
        result = app.invoke(initial_state)
        
        print(f"\n🏁 FINAL RESULT: {result}")
        print("=" * 50)

if __name__ == "__main__":
    main()
