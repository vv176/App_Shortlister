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

def node_4_check_prime(state: NumberState) -> NumberState:
    """Node 4: Check if the number is prime or composite."""
    print(f"\n🔍 NODE 4 - Checking if number is prime or composite...")
    number = state['number']
    
    # Check if number is prime
    if number < 2:
        is_prime = False
    elif number == 2:
        is_prime = True
    else:
        is_prime = True
        for i in range(2, int(number ** 0.5) + 1):
            if number % i == 0:
                is_prime = False
                break
    
    if is_prime:
        print(f"   {number} is PRIME")
        print(f"✅ NODE 4 OUTPUT: Number {number} is PRIME")
    else:
        print(f"   {number} is COMPOSITE")
        print(f"✅ NODE 4 OUTPUT: Number {number} is COMPOSITE")
    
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
    """Build the LangGraph with 4 nodes, conditional edges, and direct edges."""
    print("🏗️  Building LangGraph...")
    
    # Create the graph
    graph = StateGraph(NumberState)
    
    # Add nodes
    graph.add_node("node_1", node_1_add_random)
    graph.add_node("node_2", node_2_print_odd)
    graph.add_node("node_3", node_3_print_even)
    graph.add_node("node_4", node_4_check_prime)
    
    # Set entry point
    graph.set_entry_point("node_1")
    
    # Add conditional edge from node_1 (CONDITIONAL EDGE)
    graph.add_conditional_edges(
        "node_1",
        route_after_node1,
        {
            "node_2": "node_2",
            "node_3": "node_3"
        }
    )
    
    # Add direct edges from node_2 and node_3 to node_4 (DIRECT EDGES)
    graph.add_edge("node_2", "node_4")
    graph.add_edge("node_3", "node_4")
    
    # Add edge from node_4 to END
    graph.add_edge("node_4", END)
    
    return graph.compile()

def main():
    """Run the LangGraph example with both conditional and direct edges."""
    print("=" * 70)
    print("🎯 LANGGRAPH EXAMPLE: Conditional + Direct Edges")
    print("=" * 70)
    print("Flow: Node 1 → Router → Node 2/3 → Node 4 → END")
    print("Features: Conditional edges (1→2/3) + Direct edges (2/3→4)")
    print()
    
    # Build the graph
    app = build_graph()
    
    # Test with different starting numbers
    test_numbers = [50]
    
    for i, start_num in enumerate(test_numbers, 1):
        print(f"\n{'='*25} TEST {i} {'='*25}")
        print(f"Starting with number: {start_num}")
        print("-" * 60)
        
        # Run the graph
        initial_state = {"number": start_num}
        result = app.invoke(initial_state)
        
        print(f"\n🏁 FINAL RESULT: {result}")
        print("=" * 60)

if __name__ == "__main__":
    main()
