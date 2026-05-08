import streamlit as st
import httpx
import uuid

API = "http://localhost:8000/api"

st.set_page_config(
    page_title="FotosFollio Chat Test",
    page_icon="📸",
    layout="wide",
)

st.title("📸 FotosFollio Chat — Test UI")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "landing_msgs" not in st.session_state:
    st.session_state.landing_msgs = []
if "dashboard_msgs" not in st.session_state:
    st.session_state.dashboard_msgs = []

with st.sidebar:
    st.markdown("### Session")
    st.code(st.session_state.session_id[:20] + "...")

    if st.button("🔄 Reset Session"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.landing_msgs = []
        st.session_state.dashboard_msgs = []
        st.rerun()

    st.divider()

    if st.button("🏥 Health Check"):
        try:
            r = httpx.get("http://localhost:8000/health", timeout=5)
            st.success("✓ API is up")
            st.json(r.json())
        except Exception as e:
            st.error(f"✗ API down: {e}")

    st.divider()
    st.markdown("**Endpoints**")
    st.code("POST /api/landing/chat")
    st.code("POST /api/dashboard/chat")


def call_api_stream(endpoint: str, message: str):
    try:
        with httpx.stream(
            "POST",
            f"{API}/{endpoint}/chat",
            json={
                "message": message,
                "session_id": st.session_state.session_id,
            },
            timeout=120,
        ) as r:
            r.raise_for_status()
            for chunk in r.iter_text():
                yield chunk
    except httpx.TimeoutException:
        yield "⏱ Request timed out"
    except httpx.HTTPStatusError as e:
        yield f"❌ API error {e.response.status_code}"
    except Exception as e:
        yield f"❌ Error: {e}"


def render_tab(msgs_key: str, endpoint: str, placeholder: str):
    for msg in st.session_state[msgs_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input(placeholder)
    if user_input:
        st.session_state[msgs_key].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("thinking..."):
                answer = st.write_stream(call_api_stream(endpoint, user_input))

        st.session_state[msgs_key].append({"role": "assistant", "content": answer})


tab1, tab2 = st.tabs(["🌐 Landing Page", "📊 Dashboard"])

with tab1:
    st.caption("Tests `/api/landing/chat` — FAQ, pricing, features")
    render_tab("landing_msgs", "landing", "Ask about features...")

with tab2:
    st.caption("Tests `/api/dashboard/chat` — How to use platform")
    render_tab("dashboard_msgs", "dashboard", "Ask how to upload photos...")