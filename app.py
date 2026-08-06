import streamlit as st
import json
import os
import re
from agent import app as agent_workflow, load_memory, MEMORY_FILE

st.set_page_config(page_title="Self-Evaluating Lesson Generator", layout="wide")

st.title("🎓 Agentic Content System: Lesson Generator")
st.markdown("""
This system autonomously generates, evaluates, and self-corrects learning content. 
It grades drafts against a strict pass/fail rubric and learns from past failures across runs.
""")

# ==========================================
# SIDEBAR: CROSS-RUN MEMORY (OBSERVABILITY)
# ==========================================
with st.sidebar:
    st.header("🧠 Cross-Run Persistent Memory")
    st.write("The system learns from past failures to avoid repeating mistakes across sessions.")
    
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            failures = json.load(f)
            if failures:
                for idx, failure in enumerate(failures):
                    st.error(f"**Learned Lesson {idx+1}:** {failure}")
            else:
                st.success("No past failures logged yet. System is starting fresh!")
    else:
        st.success("No past failures logged yet. System is starting fresh!")
        
    if st.button("Clear Memory (Reset)"):
        if os.path.exists(MEMORY_FILE):
            os.remove(MEMORY_FILE)
            st.rerun()

# ==========================================
# MAIN UI: GENERATION & EVALUATION
# ==========================================
topic_input = st.text_input("Enter Lesson Topic:", value="Introduction to RAG (Retrieval-Augmented Generation)")

# 1. Initialize session state to hold the results across button clicks
if "final_state" not in st.session_state:
    st.session_state.final_state = None

if st.button("Generate Lesson", type="primary"):
    
    initial_state = {
        "topic": topic_input,
        "draft": "",
        "eval_results": {},
        "retry_count": 0,
        "memory_context": load_memory(),
        "rejection_log": []
    }
    
    with st.spinner("Agent is generating and evaluating the lesson..."):
        # 2. Save the output to session state instead of just a local variable
        st.session_state.final_state = agent_workflow.invoke(initial_state)
    
    st.success("Workflow Complete!")

# 3. Display the UI outside the button loop, looking at session state
if st.session_state.final_state is not None:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📄 Final Approved Lesson")
        st.markdown(st.session_state.final_state["draft"])
        
        # Dynamic filename generation
        safe_topic_name = re.sub(r'[^a-zA-Z0-9]', '_', topic_input).strip('_')
        file_name = f"{safe_topic_name}_Lesson.md"
        
        st.download_button(
            label="⬇️ Download Lesson (.md)",
            data=st.session_state.final_state["draft"],
            file_name=file_name,
            mime="text/markdown"
        )
        
    with col2:
        st.subheader("🔍 Evaluation Results")
        
        results = st.session_state.final_state["eval_results"]
        st.write("**Rubric Checks:**")
        st.write("✅ Accurate & Grounded" if results.get("is_accurate") else "❌ Accurate & Grounded")
        st.write("✅ Beginner Friendly" if results.get("is_beginner_friendly") else "❌ Beginner Friendly")
        st.write("✅ Uses Examples" if results.get("has_examples") else "❌ Uses Examples")
        st.write("✅ Covers Key Points" if results.get("covers_key_points") else "❌ Covers Key Points")
        st.write("✅ No Jargon" if results.get("no_unexplained_jargon") else "❌ No Jargon")
        st.write("✅ Coherent Flow" if results.get("coherent_flow") else "❌ Coherent Flow")
        
        st.divider()
        st.subheader("🔄 Regeneration Log")
        rejections = st.session_state.final_state["rejection_log"]
        
        if not rejections:
            st.success("Passed on the first try! No regenerations needed.")
        else:
            st.warning(f"Took {len(rejections)} retries/evaluations.")
            for idx, log in enumerate(rejections):
                with st.expander(f"Attempt {idx + 1} Failure Reason"):
                    st.write(log)