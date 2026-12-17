import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from rag_core import ensure_indexed, ask, is_unanswered

st.set_page_config(
    page_title="YouTube RAG Chat",
    page_icon="🎬",
    layout="wide",
)

state = st.session_state
state.setdefault("messages", [])
state.setdefault("start", 0)

def jump(seconds):
    state.start = seconds
def quick(text):
    state.pending = text
def clock(seconds):
    m, s = divmod(seconds, 60)
    return f"{m}:{s:02d}"


st.title("🎬 Chat with a YouTube video")
st.write(
    "Ask a video anything, then jump "
    "to where it was said."
)

url = st.text_input(
    "YouTube link",
    placeholder="Paste a link here",
)

if st.button("Open video", type="primary"):
    try:
        with st.spinner("Reading it..."):
            vid, vs = ensure_indexed(url)
        state.video_id = vid
        state.vectorstore = vs
        state.messages = []
        state.start = 0
    except Exception as e:
        st.error(f"Couldn't open it: {e}")

if "video_id" not in state:
    st.stop()

video_id = state.video_id
left, right = st.columns(
    2, gap="large"
)

with left:
    st.video(
        f"https://youtu.be/{video_id}",
        start_time=state.start,
        autoplay=state.start > 0,
    )
    prompts = {
        "Main idea":
            "What is the main idea?",
        "Key tips":
            "What tips are given?",
        "Quiz me":
            "Ask me 3 questions on it",
    }
    cols = st.columns(3)
    for col, (label, text) in zip(
        cols, prompts.items()
    ):
        col.button(
            label,
            on_click=quick,
            args=(text,),
            use_container_width=True,
        )

with right:
    chat = st.container(height=460)
    typed = st.chat_input(
        "Ask about this video"
    )

    with chat:
        for i, m in enumerate(
            state.messages
        ):
            with st.chat_message(
                m["role"]
            ):
                st.markdown(m["content"])
                row = st.container(
                    horizontal=True,
                    gap="small",
                )
                for t in m.get(
                    "sources", []
                ):
                    row.button(
                        f"▶ {clock(t)}",
                        key=f"{i}-{t}",
                        on_click=jump,
                        args=(t,),
                    )

    question = (
        typed
        or state.pop("pending", None)
    )

    if question:
        history = []
        for m in state.messages[-6:]:
            kind = (
                HumanMessage
                if m["role"] == "user"
                else AIMessage
            )
            history.append(
                kind(content=m["content"])
            )

        with chat, st.spinner("Looking..."):
            answer, docs, _ = ask(
                question,
                video_id,
                state.vectorstore,
                history,
            )

        if is_unanswered(answer):
            answer = (
                "I couldn't find that "
                "in the video."
            )
            sources = []
        else:
            sources = sorted({
                int(
                    d.metadata["start_time"]
                )
                for d in docs
            })

        state.messages += [
            {
                "role": "user",
                "content": question,
            },
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
            },
        ]
        st.rerun()