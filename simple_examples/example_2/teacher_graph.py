from typing import TypedDict, Optional
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# Define the state
class TeacherState(TypedDict):
    question: str
    subject: Optional[str]
    answer: Optional[str]
    hinglish_answer: Optional[str]

def get_openai_client():
    """Get OpenAI client with API key from environment."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")
    return OpenAI(api_key=api_key)

def router_node(state: TeacherState) -> TeacherState:
    """Router: Classify the question as maths, science, or history using LLM."""
    print(f"🔀 ROUTER NODE - Classifying question...")
    print(f"   Question: {state['question']}")
    
    client = get_openai_client()
    
    # Define function schema for classification
    functions = [
        {
            "name": "classify_question",
            "description": "Classify the question into one of three subjects",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "enum": ["maths", "science", "history"],
                        "description": "The subject category of the question"
                    }
                },
                "required": ["subject"]
            }
        }
    ]
    
    system_prompt = """You are a question classifier. Your job is to classify student questions into exactly one of three categories: maths, science, or history.

Rules:
- If the question involves numbers, calculations, equations, algebra, geometry, or mathematical concepts → "maths"
- If the question involves biology, physics, chemistry, nature, experiments, or scientific concepts → "science"  
- If the question involves past events, dates, historical figures, wars, civilizations, or historical concepts → "history"

You must respond with ONLY one of these three words: maths, science, or history.
Do not provide any explanation or additional text."""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Classify this question: {state['question']}"}
            ],
            functions=functions,
            function_call={"name": "classify_question"}
        )
        
        # Extract classification result
        function_call = response.choices[0].message.function_call
        if function_call and function_call.name == "classify_question":
            try:
                arguments = json.loads(function_call.arguments)
                subject = arguments.get("subject", "maths")
            except json.JSONDecodeError:
                subject = "maths"  # fallback
        else:
            subject = "maths"  # fallback
            
        state['subject'] = subject
        print(f"✅ ROUTER OUTPUT: Classified as '{subject}'")
        return state
        
    except Exception as e:
        print(f"❌ Router error: {e}")
        state['subject'] = "maths"  # fallback
        return state

def maths_node(state: TeacherState) -> TeacherState:
    """Maths Node: Generate detailed answer for maths questions using LLM."""
    print(f"\n🧮 MATHS NODE - Generating maths answer...")
    
    client = get_openai_client()
    
    system_prompt = """You are an expert mathematics teacher. Provide a clear, step-by-step explanation for the student's maths question.

Guidelines:
- Break down complex problems into simple steps
- Use clear mathematical notation
- Provide examples where helpful
- Be encouraging and supportive
- Keep explanations concise but comprehensive"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Answer this maths question: {state['question']}"}
            ]
        )
        
        answer = response.choices[0].message.content
        state['answer'] = answer
        print(f"✅ MATHS OUTPUT: Generated {len(answer)} character answer")
        return state
        
    except Exception as e:
        print(f"❌ Maths node error: {e}")
        state['answer'] = "Sorry, I couldn't generate a maths answer at this time."
        return state

def science_node(state: TeacherState) -> TeacherState:
    """Science Node: Generate detailed answer for science questions using LLM."""
    print(f"\n🔬 SCIENCE NODE - Generating science answer...")
    
    client = get_openai_client()
    
    system_prompt = """You are an expert science teacher. Provide a clear, educational explanation for the student's science question.

Guidelines:
- Explain scientific concepts in simple terms
- Use analogies and examples to make it relatable
- Include relevant scientific principles
- Be accurate and informative
- Encourage curiosity and further learning"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Answer this science question: {state['question']}"}
            ]
        )
        
        answer = response.choices[0].message.content
        state['answer'] = answer
        print(f"✅ SCIENCE OUTPUT: Generated {len(answer)} character answer")
        return state
        
    except Exception as e:
        print(f"❌ Science node error: {e}")
        state['answer'] = "Sorry, I couldn't generate a science answer at this time."
        return state

def history_node(state: TeacherState) -> TeacherState:
    """History Node: Generate detailed answer for history questions using LLM."""
    print(f"\n📚 HISTORY NODE - Generating history answer...")
    
    client = get_openai_client()
    
    system_prompt = """You are an expert history teacher. Provide an engaging, educational explanation for the student's history question.

Guidelines:
- Present historical facts clearly and accurately
- Provide context and background information
- Use storytelling techniques to make it interesting
- Connect events to broader historical themes
- Encourage critical thinking about the past"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Answer this history question: {state['question']}"}
            ]
        )
        
        answer = response.choices[0].message.content
        state['answer'] = answer
        print(f"✅ HISTORY OUTPUT: Generated {len(answer)} character answer")
        return state
        
    except Exception as e:
        print(f"❌ History node error: {e}")
        state['answer'] = "Sorry, I couldn't generate a history answer at this time."
        return state

def hinglish_node(state: TeacherState) -> TeacherState:
    """Hinglish Node: Translate English answer to Hinglish using LLM."""
    print(f"\n🔄 HINGLISH NODE - Translating to Hinglish...")
    
    client = get_openai_client()
    
    system_prompt = """You are a translator who converts English text to Hinglish (Hindi + English mix).

Guidelines:
- Use a natural mix of Hindi and English words
- Keep technical terms in English when appropriate
- Make it sound conversational and natural
- Maintain the educational tone
- Use common Hindi words that students would understand
- Keep the structure and meaning intact"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Translate this answer to Hinglish: {state['answer']}"}
            ]
        )
        
        hinglish_answer = response.choices[0].message.content
        state['hinglish_answer'] = hinglish_answer
        print(f"✅ HINGLISH OUTPUT: Generated {len(hinglish_answer)} character Hinglish answer")
        return state
        
    except Exception as e:
        print(f"❌ Hinglish node error: {e}")
        state['hinglish_answer'] = "Sorry, translation mein problem aa gayi hai."
        return state

def route_after_router(state: TeacherState) -> str:
    """Router: Decide which subject node to go to based on classification."""
    subject = state.get('subject', 'maths')
    print(f"\n🔄 ROUTER - Routing to {subject} node...")
    
    if subject == "maths":
        return "maths"
    elif subject == "science":
        return "science"
    else:  # history
        return "history"

def build_graph():
    """Build the LangGraph with LLM-powered nodes."""
    print("🏗️  Building Teacher LangGraph...")
    
    # Create the graph
    graph = StateGraph(TeacherState)
    
    # Add nodes
    graph.add_node("router", router_node)
    graph.add_node("maths", maths_node)
    graph.add_node("science", science_node)
    graph.add_node("history", history_node)
    graph.add_node("hinglish", hinglish_node)
    
    # Set entry point
    graph.set_entry_point("router")
    
    # Add conditional edge from router
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "maths": "maths",
            "science": "science",
            "history": "history"
        }
    )
    
    # Add direct edges from subject nodes to hinglish
    graph.add_edge("maths", "hinglish")
    graph.add_edge("science", "hinglish")
    graph.add_edge("history", "hinglish")
    
    # Add edge from hinglish to END
    graph.add_edge("hinglish", END)
    
    return graph.compile()

def main():
    """Run the Teacher LangGraph example with LLM integration."""
    print("=" * 80)
    print("🎓 TEACHER LANGGRAPH EXAMPLE: LLM-Powered Educational Assistant")
    print("=" * 80)
    print("Flow: Router (LLM) → Subject Node (LLM) → Hinglish Node (LLM) → END")
    print("Features: Multiple LLM calls, Function calling, State management")
    print()
    
    # Build the graph
    app = build_graph()
    
    # Test with different questions
    test_questions = [
        "What is the Pythagorean theorem?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*30} TEST {i} {'='*30}")
        print(f"Question: {question}")
        print("-" * 70)
        
        # Run the graph
        initial_state = {"question": question}
        result = app.invoke(initial_state)
        
        print(f"\n🏁 FINAL RESULT:")
        print(f"   Subject: {result.get('subject')}")
        print(f"   English Answer: {result.get('answer', '')}...")
        print(f"   Hinglish Answer: {result.get('hinglish_answer', '')}...")
        print("=" * 70)

if __name__ == "__main__":
    main()
