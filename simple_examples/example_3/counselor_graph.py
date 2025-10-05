from typing import TypedDict, Optional, Annotated
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from operator import add

# Load environment variables
load_dotenv()

# Define the state
class CounselorState(TypedDict):
    student_question: str
    counselor_response: Optional[str]
    fact_check_feedback: Optional[str]
    empathy_feedback: Optional[str]
    final_response: Optional[str]

def get_openai_client():
    """Get OpenAI client with API key from environment."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")
    return OpenAI(api_key=api_key)

def counselor_node(state: CounselorState) -> CounselorState:
    """Counselor Node: Generate initial counseling response using LLM."""
    print(f"🧑‍💼 COUNSELOR NODE - Generating initial response...")
    print(f"   Student Question: {state['student_question']}")
    
    client = get_openai_client()
    
    system_prompt = """You are an experienced educational counselor. Provide thoughtful, supportive advice to students about their academic and career concerns.

Guidelines:
- Be encouraging and understanding
- Provide practical, actionable advice
- Consider the student's background and situation
- Address both academic and emotional aspects
- Be honest about challenges while maintaining hope
- Suggest concrete next steps
- Keep the tone warm and professional"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Please provide counseling advice for this student question: {state['student_question']}"}
            ]
        )
        
        counselor_response = response.choices[0].message.content
        state['counselor_response'] = counselor_response
        print(f"✅ COUNSELOR OUTPUT: Generated {len(counselor_response)} character response")
        return state
        
    except Exception as e:
        print(f"❌ Counselor error: {e}")
        state['counselor_response'] = "I apologize, but I'm having trouble generating a response right now. Please try again later."
        return state

def fact_checker_node(state: CounselorState) -> CounselorState:
    """Fact Checker Node: Review response for factual accuracy and suggest improvements."""
    print(f"\n🔍 FACT CHECKER NODE - Reviewing factual accuracy...")
    
    client = get_openai_client()
    
    system_prompt = """You are a fact-checker for educational counseling responses. Review the counselor's response for factual accuracy and suggest improvements.

Your task:
1. Identify any factual inaccuracies in the response
2. Suggest additional accurate facts that could strengthen the advice
3. Point out any misleading or incorrect information
4. Provide specific corrections or additions

Format your feedback as:
- "FACTUAL ISSUES: [list any inaccuracies]"
- "SUGGESTED ADDITIONS: [list additional facts to include]"
- "OVERALL ASSESSMENT: [brief summary]"

Be constructive and specific in your feedback."""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Review this counseling response for factual accuracy:\n\nStudent Question: {state['student_question']}\n\nCounselor Response: {state['counselor_response']}"}
            ]
        )
        
        fact_feedback = response.choices[0].message.content
        # Only update the fact_check_feedback field
        return {"fact_check_feedback": fact_feedback}
        
    except Exception as e:
        print(f"❌ Fact checker error: {e}")
        return {"fact_check_feedback": "Unable to perform fact check at this time."}

def empathy_checker_node(state: CounselorState) -> CounselorState:
    """Empathy Checker Node: Review response for empathy and emotional support."""
    print(f"\n💝 EMPATHY CHECKER NODE - Reviewing emotional support...")
    
    client = get_openai_client()
    
    system_prompt = """You are an empathy checker for educational counseling responses. Review the counselor's response for emotional support and empathy.

Your task:
1. Assess the level of empathy and emotional support in the response
2. Identify areas where the response could be more understanding or supportive
3. Suggest specific improvements to make the response more empathetic
4. Point out any language that might be too harsh or dismissive

Format your feedback as:
- "EMPATHY LEVEL: [assessment of current empathy]"
- "SUGGESTED IMPROVEMENTS: [specific suggestions for more empathy]"
- "EMOTIONAL SUPPORT: [ways to better support the student emotionally]"

Focus on making the response more warm, understanding, and supportive."""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Review this counseling response for empathy and emotional support:\n\nStudent Question: {state['student_question']}\n\nCounselor Response: {state['counselor_response']}"}
            ]
        )
        
        empathy_feedback = response.choices[0].message.content
        # Only update the empathy_feedback field
        return {"empathy_feedback": empathy_feedback}
        
    except Exception as e:
        print(f"❌ Empathy checker error: {e}")
        return {"empathy_feedback": "Unable to perform empathy check at this time."}

def consolidator_node(state: CounselorState) -> CounselorState:
    """Consolidator Node: Generate final response incorporating all feedback."""
    print(f"\n🔄 CONSOLIDATOR NODE - Creating final response...")
    
    client = get_openai_client()
    print(state['student_question'])
    print("--------------------------------")
    print(state['counselor_response'])
    print("--------------------------------")
    print(state['fact_check_feedback'])
    print("--------------------------------")
    print(state['empathy_feedback'])
    print("--------------------------------")
    system_prompt = """You are a consolidator that creates the final, improved counseling response by incorporating feedback from fact checkers and empathy checkers.

Your task:
1. Take the original counselor response
2. Incorporate the factual corrections and additions
3. Apply the empathy and emotional support improvements
4. Create a final response that is both factually accurate and emotionally supportive
5. Maintain the counselor's original intent while improving it

Guidelines:
- Keep the response natural and flowing
- Don't just append feedback - integrate it seamlessly
- Maintain a warm, supportive tone
- Ensure all facts are accurate
- Make sure the response is empathetic and encouraging
- Keep the practical advice intact"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"""Create the final counseling response by incorporating all feedback:

STUDENT QUESTION: {state['student_question']}

ORIGINAL COUNSELOR RESPONSE: {state['counselor_response']}

FACT CHECK FEEDBACK: {state['fact_check_feedback']}

EMPATHY CHECK FEEDBACK: {state['empathy_feedback']}

Please create a final response that incorporates the improvements suggested by both checkers."""}
            ]
        )
        
        final_response = response.choices[0].message.content
        print(f"✅ CONSOLIDATOR OUTPUT: Generated {len(final_response)} character final response")
        return {"final_response": final_response}
        
    except Exception as e:
        print(f"❌ Consolidator error: {e}")
        return {"final_response": "I apologize, but I'm unable to generate the final response at this time."}

def build_graph():
    """Build the LangGraph with parallel processing and feedback consolidation."""
    print("🏗️  Building Counselor LangGraph...")
    
    # Create the graph
    graph = StateGraph(CounselorState)
    
    # Add nodes
    graph.add_node("counselor", counselor_node)
    graph.add_node("fact_checker", fact_checker_node)
    graph.add_node("empathy_checker", empathy_checker_node)
    graph.add_node("consolidator", consolidator_node)
    
    # Set entry point
    graph.set_entry_point("counselor")
    
    # Add parallel edges from counselor to both checkers (FAN-OUT)
    graph.add_edge("counselor", "fact_checker")
    graph.add_edge("counselor", "empathy_checker")
    
    # Add edges from both checkers to consolidator (FAN-IN)
    graph.add_edge("fact_checker", "consolidator")
    graph.add_edge("empathy_checker", "consolidator")
    
    # Add edge from consolidator to END
    graph.add_edge("consolidator", END)
    
    return graph.compile()

def main():
    """Run the Counselor LangGraph example with parallel processing."""
    print("=" * 90)
    print("🎓 COUNSELOR LANGGRAPH EXAMPLE: Parallel Processing & Feedback Consolidation")
    print("=" * 90)
    print("Flow: Counselor → [Fact Checker + Empathy Checker] → Consolidator → END")
    print("Features: Parallel execution, State merging, LLM integration, Fan-out/Fan-in")
    print()
    
    # Build the graph
    app = build_graph()
    
    # Test with different counseling questions
    test_questions = [
        "I'm pretty weak in maths and physics. I have just passed my class 12th. Should I prepare for IIT JEE?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*35} TEST {i} {'='*35}")
        print(f"Student Question: {question}")
        print("-" * 80)
        
        # Run the graph
        initial_state = {"student_question": question}
        result = app.invoke(initial_state)
        
        print(f"\n🏁 FINAL RESULT:")
        print(f"   Final Response: {result.get('final_response', '')}...")
        print("=" * 80)

if __name__ == "__main__":
    main()
