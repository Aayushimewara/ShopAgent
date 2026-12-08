import os
import tempfile

import streamlit as st

import memory
from db import DEFAULT_USER_ID
from shopping_agent import run_agent

st.set_page_config(page_title="AI Shopping Assistant", page_icon="🛒", layout="wide")

st.title("🛒 AI Shopping Assistant")
st.caption("Tell me what you want — I'll search, rate, and order the best match for you.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def agent_history() -> list[dict]:
    """Only role/content go to the agent (UI extras such as the trace stay in the UI)."""
    return [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]


def respond(spinner_text: str) -> bool:
    with st.chat_message("assistant"):
        with st.spinner(spinner_text):
            try:
                result = run_agent(user_id, agent_history())
            except Exception as exc:  # e.g. missing GROQ_API_KEY / network
                st.error(f"Something went wrong talking to the model: {exc}")
                st.session_state.messages.pop()  # drop the unanswered user turn
                return False
        st.markdown(result.text.replace("$", r"\$"))
        if result.tool_calls:
            with st.expander("Agent trace (tools called)"):
                st.json(result.tool_calls)
    st.session_state.messages.append(
        {"role": "assistant", "content": result.text, "trace": result.tool_calls, "blocked": result.blocked}
    )
    return True


# ---------------------------------------------------------------------------
# Sidebar — user, memory, image search
# ---------------------------------------------------------------------------
with st.sidebar:
    user_id = st.text_input("Your user ID", value=DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    st.caption("Preferences and orders are saved per user ID.")

    prefs = memory.get_preferences(user_id)
    with st.expander("🧠 Saved preferences", expanded=bool(prefs)):
        if prefs:
            st.json(prefs)
            if st.button("Clear all preferences"):
                memory.clear_preference(user_id)
                st.rerun()
        else:
            st.write("None yet. Try: *I always prefer organic* or *never show me anything over $20*.")

    history = memory.get_order_history(user_id, limit=5)
    with st.expander("📦 Recent orders"):
        s = history["summary"]
        st.write(f"{s['total_orders']} orders · ${s['total_spent']:.2f} total")
        for o in history["orders"]:
            st.write(f"#{o['order_id']} {o['product_name']} — ${o['price']:.2f}")

    st.header("Shop by Image")
    st.caption("Upload a photo of a product and I'll find similar items in our store.")
    uploaded_file = st.file_uploader("Upload product image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file:
        st.image(uploaded_file, use_container_width=True)

    if uploaded_file and st.button("Find similar products", use_container_width=True):
        suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            image_path = tmp.name

        prompt = (
            "I uploaded a product image. Please analyze it and find similar products "
            f"in the store. Image path: {image_path}"
        )
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.pending_image = uploaded_file.name
        st.rerun()

# ---------------------------------------------------------------------------
# Render history — friendlier label for image-search messages
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and msg["content"].startswith("I uploaded a product image"):
            filename = msg["content"].split("Image path:")[-1].strip()
            st.markdown(f"Searching by image: **{os.path.basename(filename)}**")
        else:
            st.markdown(msg["content"].replace("$", r"\$"))
            if msg.get("trace"):
                with st.expander("Agent trace (tools called)"):
                    st.json(msg["trace"])

# ---------------------------------------------------------------------------
# Run agent for an image upload
# ---------------------------------------------------------------------------
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user" \
        and "pending_image" in st.session_state:
    ok = respond("Analyzing image and searching…")
    del st.session_state.pending_image
    if ok:
        st.rerun()

# ---------------------------------------------------------------------------
# Text input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("e.g. I want organic honey under $15 with 4+ rating"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    if respond("Thinking…"):
        st.rerun()
