import gradio as gr
from shared_functions import *
from typing import List, Dict
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from ibm_watsonx_ai.foundation_models import ModelInference

# ---------------- IBM watsonx.ai Configuration ---------------- #
my_credentials = {"url": "https://us-south.ml.cloud.ibm.com"}
model_id = 'ibm/granite-3-3-8b-instruct'
gen_parms = {"max_new_tokens": 400}
project_id = "skills-network"
space_id = None
verify = False

model = ModelInference(
    model_id=model_id,
    credentials=my_credentials,
    params=gen_parms,
    project_id=project_id,
    space_id=space_id,
    verify=verify,
)

# ---------------- Data Initialization ---------------- #
food_items = load_food_data('./FoodDataSet.json')
collection = create_similarity_search_collection(
    "enhanced_rag_food_chatbot",
    {'description': 'Enhanced RAG chatbot with IBM watsonx.ai integration'}
)
populate_similarity_collection(collection, food_items)

# ---------------- Helper Functions ---------------- #
def prepare_context_for_llm(query: str, search_results: List[Dict]) -> str:
    if not search_results:
        return "No relevant food items found in the database."

    context_parts = ["Here are the most relevant food options based on your query:"]
    for i, result in enumerate(search_results[:3], 1):
        info = f"""
Option {i}: {result['food_name']}
  - Description: {result['food_description']}
  - Cuisine: {result['cuisine_type']}
  - Calories: {result['food_calories_per_serving']} per serving
  - Ingredients: {result.get('food_ingredients', 'N/A')}
  - Health benefits: {result.get('food_health_benefits', 'N/A')}
  - Taste: {result.get('taste_profile', 'N/A')}
  - Similarity: {result['similarity_score']*100:.1f}%
"""
        context_parts.append(info)
    return "\n".join(context_parts)


def generate_llm_rag_response(query: str, search_results: List[Dict]) -> str:
    """Generate response using IBM Granite with retrieved context"""
    context = prepare_context_for_llm(query, search_results)
    prompt = f"""You are a friendly food recommendation assistant.
User query: "{query}"

Retrieved food data:
{context}

Please:
1. Recommend 2-3 foods that best match.
2. Explain briefly why.
3. Mention cuisine, calories, or benefits.
4. Keep tone conversational and concise.

Response:"""

    try:
        response = model.generate(prompt=prompt, params=None)
        if response and "results" in response:
            text = response["results"][0]["generated_text"].strip()
            if len(text) > 50:
                return text
    except Exception as e:
        print("LLM Error:", e)

    # Fallback
    if search_results:
        top = search_results[0]
        return f"I recommend {top['food_name']} ({top['cuisine_type']}, {top['food_calories_per_serving']} cal). It’s a great match for '{query}'."
    return "Sorry, I couldn't find a good match for your request."


def rag_chat(query, history):
    """Handles chat messages from Gradio"""
    if not query:
        return history + [("You didn’t type anything!", None)]

    search_results = perform_similarity_search(collection, query, 3)
    if not search_results:
        bot_reply = "I couldn’t find matching foods. Try rephrasing!"
    else:
        bot_reply = generate_llm_rag_response(query, search_results)

    history = history + [(query, bot_reply)]
    return history


def compare_queries(query1, query2):
    """Compares two food queries"""
    results1 = perform_similarity_search(collection, query1, 3)
    results2 = perform_similarity_search(collection, query2, 3)

    context1 = prepare_context_for_llm(query1, results1)
    context2 = prepare_context_for_llm(query2, results2)

    comparison_prompt = f"""Compare two user food requests:

Query 1: {query1}
{context1}

Query 2: {query2}
{context2}

Please summarize the key differences, similarities, and best picks for each."""
    try:
        resp = model.generate(prompt=comparison_prompt, params=None)
        if resp and "results" in resp:
            return resp["results"][0]["generated_text"].strip()
    except:
        pass
    return f"Comparison between '{query1}' and '{query2}' could not be generated."


def show_help():
    return """🍽️ **Enhanced RAG Food Recommendation Chatbot Help**

**How to ask:**
- “Healthy Italian pasta under 350 calories”
- “Spicy comfort food for dinner”
- “High-protein breakfast ideas”

**Features:**
- 🔍 Vector similarity search via ChromaDB  
- 🧠 Context-aware AI recommendations (IBM Granite)  
- 📊 Shows cuisine, calories & benefits  
- 🔄 Compare mode to analyze two preferences
"""

# ---------------- Gradio UI ---------------- #
with gr.Blocks(title="🍽️ Enhanced RAG Food Chatbot") as demo:
    gr.Markdown("# 🍽️ Enhanced RAG Food Recommendation Chatbot")
    gr.Markdown("**Powered by IBM watsonx.ai + ChromaDB + Granite LLM**")

    with gr.Tab("💬 Chat"):
        chatbot = gr.Chatbot(label="Food Assistant")
        msg = gr.Textbox(placeholder="Ask for a food recommendation...", label="Your Query")
        submit_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear Chat")

        submit_btn.click(rag_chat, [msg, chatbot], chatbot)
        msg.submit(rag_chat, [msg, chatbot], chatbot)
        clear_btn.click(lambda: [], None, chatbot)

    with gr.Tab("🔄 Compare Two Queries"):
        q1 = gr.Textbox(label="Query 1", placeholder="e.g., high-protein breakfast")
        q2 = gr.Textbox(label="Query 2", placeholder="e.g., low-carb dinner")
        compare_btn = gr.Button("Compare")
        comparison_output = gr.Textbox(label="AI Comparison", lines=10)

        compare_btn.click(compare_queries, [q1, q2], comparison_output)

    with gr.Tab("📖 Help"):
        help_output = gr.Markdown(show_help())

# ---------------- Run App ---------------- #
if __name__ == "__main__":
    demo.launch()
