import json
import os
from typing import TypedDict, List
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# 1. CROSS-RUN MEMORY SETUP
# ==========================================
MEMORY_FILE = "eval_memory.json"

def load_memory() -> str:
    """Loads historical failure patterns to inject into the generator prompt."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            failures = json.load(f)
            if failures:
                return "Avoid these past mistakes:\n" + "\n".join([f"- {m}" for m in failures])
    return "No past failure data. Write the best lesson possible."

def save_to_memory(failure_reason: str):
    """Saves a new failure reason to persistent memory for future runs."""
    failures = []
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            failures = json.load(f)
    if failure_reason and failure_reason not in failures and failure_reason.lower() != "none":
        failures.append(failure_reason)
        with open(MEMORY_FILE, "w") as f:
            json.dump(failures, f, indent=4)

# ==========================================
# 2. STATE & SCHEMA DEFINITIONS
# ==========================================
class AgentState(TypedDict):
    topic: str
    draft: str
    eval_results: dict
    retry_count: int
    memory_context: str
    rejection_log: List[str]

class EvaluationRubric(BaseModel):
    """Strict binary pass/fail rubric with no partial credit."""
    is_accurate: bool = Field(description="Is the content factually accurate and internally consistent?")
    is_beginner_friendly: bool = Field(description="Is the language suitable for a 12th-grade graduate with limited English?")
    has_examples: bool = Field(description="Does it teach using at least one concrete example?")
    covers_key_points: bool = Field(description="Does it cover what it is, why it matters, and how it works?")
    no_unexplained_jargon: bool = Field(description="Is the text completely free of unexplained technical jargon?")
    coherent_flow: bool = Field(description="Does the lesson have a logical, easy-to-follow teaching flow?")
    failure_reason: str = Field(description="If ANY of the above are false, explain exactly what failed and why. If all true, output 'None'.")

# ==========================================
# 3. LLM SETUP
# ==========================================
# Generator model
generator_llm = ChatOllama(model="qwen3.5:9b", temperature=0.3,keep_alive=False)
# Evaluator model (DeepSeek R1 or Gemma)
eval_llm = ChatOllama(model="deepseek-r1:8b", temperature=0.1, keep_alive=False).with_structured_output(EvaluationRubric)

# ==========================================
# 4. GRAPH NODES
# ==========================================
def generate_lesson(state: AgentState) -> dict:
    """Generates or regenerates the lesson draft."""
    topic = state["topic"]
    memory = state.get("memory_context", load_memory())
    rejection_log = state.get("rejection_log", [])
    
    prompt = f"""
    You are an expert AI tutor writing a direct, standalone lesson on '{topic}'.
    Target Audience: 12th-grade graduate from India, limited English vocabulary, wants to kickstart an AI career. 
    You are writing DIRECTLY to this student.
    
    CRITICAL RESTRICTIONS:
    - Write the actual lesson content meant for the student to read.
    - DO NOT write a lesson plan, syllabus, or teacher's guide.
    - DO NOT include stage directions (e.g., "Teacher:", "Visual:", "Activity:").
    - DO NOT include conversational filler like "Here is a draft" or "Let me know what you think."
    
    CONTENT REQUIREMENTS:
    - Cover what it is, why it matters, and how it works. 
    - Use concrete examples. 
    - No unexplained jargon.
    
    Cross-Run Memory (Learn from past runs across sessions):
    {memory}
    """
    
    if rejection_log:
        prompt += f"\n\nURGENT: Your previous draft failed for the following reason. Fix it immediately:\n{rejection_log[-1]}"
        
    response = generator_llm.invoke(prompt)
    
    return {
        "draft": response.content,
        "memory_context": memory
    }

def evaluate_lesson(state: AgentState) -> dict:
    """Evaluates the draft strictly against the rubric and manages state updates safely inside the node."""
    draft = state["draft"]
    rejections = list(state.get("rejection_log", []))
    retries = state.get("retry_count", 0)
    
    eval_prompt = ChatPromptTemplate.from_template("""
    You are a strict, binary evaluator grading a lesson. 
    Analyze the following lesson and fill out the evaluation rubric.
    NO PARTIAL CREDIT. If a single unexplained jargon word exists, fail it.
    
    Lesson Draft:
    {draft}
    """)
    
    chain = eval_prompt | eval_llm
    result = chain.invoke({"draft": draft})
    
    # Use Pydantic v2 model_dump()
    eval_dict = result.model_dump()
    
    passed_all = all([
        eval_dict["is_accurate"],
        eval_dict["is_beginner_friendly"],
        eval_dict["has_examples"],
        eval_dict["covers_key_points"],
        eval_dict["no_unexplained_jargon"],
        eval_dict["coherent_flow"]
    ])
    
    eval_dict["passed_all"] = passed_all
    
    if not passed_all:
        reason = eval_dict.get("failure_reason", "Failed evaluation rubric.")
        rejections.append(reason)
        save_to_memory(reason) # Save failure reason to persistent cross-run memory
        retries += 1

    return {
        "eval_results": eval_dict,
        "rejection_log": rejections,
        "retry_count": retries
    }

# ==========================================
# 5. PURE ROUTING LOGIC (NO SIDE EFFECTS)
# ==========================================
def should_regenerate(state: AgentState) -> str:
    """Read-only router. Decides path based on state without mutating state."""
    results = state.get("eval_results", {})
    retries = state.get("retry_count", 0)
    
    if results.get("passed_all", False):
        return "pass"
    if retries >= 2:
        return "max_retries_reached"
    return "retry"

# ==========================================
# 6. BUILD AND COMPILE GRAPH
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("generate", generate_lesson)
workflow.add_node("evaluate", evaluate_lesson)

workflow.set_entry_point("generate")
workflow.add_edge("generate", "evaluate")

workflow.add_conditional_edges(
    "evaluate",
    should_regenerate,
    {
        "pass": END,
        "retry": "generate",
        "max_retries_reached": END
    }
)

app = workflow.compile()



# ==========================================
# 7. EXECUTION (CLI)
# ==========================================
if __name__ == "__main__":
    import pprint
    
    initial_state = {
        "topic": "Introduction to RAG (Retrieval-Augmented Generation)",
        "draft": "",
        "eval_results": {},
        "retry_count": 0,
        "memory_context": load_memory(),
        "rejection_log": []
    }
    
    print("🚀 Starting Agentic Pipeline (Headless Mode)...\n")
    final_state = app.invoke(initial_state)
    
    print("="*50)
    print("FINAL LESSON DRAFT:")
    print("="*50)
    print(final_state["draft"])
    print("\n" + "="*50)
    print("EVALUATION LOG:")
    print("="*50)
    pprint.pprint(final_state["eval_results"])
    
    if final_state["rejection_log"]:
        print("\n🔄 Rejection History (Retries triggered):")
        for log in final_state["rejection_log"]:
            print(f"- {log}")