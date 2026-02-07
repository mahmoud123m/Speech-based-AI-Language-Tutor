import streamlit as st
from ASR import whisper_asr as asr
from NLP import nlp_model as model
from TTS import tts_engine as tts
import tempfile

# =========================
# UI
# =========================
st.set_page_config(page_title="Live AI Conversation", layout="centered")

st.title("🗣️ Live AI Conversation")
st.caption("Speak naturally — analyze grammar only when you want")

# =========================
# SESSION STATE
# =========================
if "responses" not in st.session_state:
    st.session_state.responses = {"user" :[], "assistant":[]}

# =========================
# SETTINGS
# =========================
st.sidebar.title("⚙️ Settings")
enable_tts = st.sidebar.toggle("🔊 Enable Text-to-Speech", value=True)

# =========================
# RENDER ANALYSIS FUNCTION
# =========================
def render_analysis(results):
    st.markdown("## 🧠 Conversation Analysis")

    for i, item in enumerate(results, start=1):
        conversation = item["conversation"]
        text_data = item["text"]
        mistakes = text_data.get("mistakes", [])
        feedback = text_data.get("feedback", "")

        # =========================
        # Conversation container
        # =========================
        with st.container(border=True):
            st.markdown(f"### 💬 Conversation {i}")
            st.markdown(f"**{conversation}**")
            # =========================
            # Mistakes (if any)
            # =========================
            if mistakes:
                st.markdown("#### ⚠️ Feedback")
                st.warning(feedback)
                with st.expander(f"⚠️ Mistakes found ({len(mistakes)})"):
                    for idx, m in enumerate(mistakes, start=1):
                        st.markdown(f"**Mistake {idx}**")
                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("❌ **Original**")
                            st.code(m["original_text"], language="text")

                        with col2:
                            st.markdown("✅ **Corrected**")
                            st.code(m["corrected_text"], language="text")

                        st.markdown("📌 **Explanation**")
                        st.info(m["explanation"])

                        st.divider()
            else:
                st.markdown("#### ✅ Feedback")
                st.success(feedback)
                st.markdown("🎉 **No mistakes found — great job!**")

        st.write("")  # spacing

# =========================
# AUDIO INPUT
# =========================
audio = st.file_uploader("🎤 Upload audio (wav/mp3)", type=["wav", "mp3", "m4a"])

if audio and st.button("🚀 Send"):
    with st.spinner("🤖 Thinking..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio.read())
            audio_path = tmp.name
            text = asr.speech_to_text(audio_path)

        reply = model.generate_reply(text,st.session_state.responses)
        st.session_state.responses["user"].append(text)
        st.session_state.responses["assistant"].append(reply)
    if reply:
        tts_audio = tts.text_to_speech(reply)
        
        st.markdown("### 🗣 User:")
        st.write("You:", text)

        st.markdown("### 🤖 Assistant:")
        st.write("AI:",reply)
        # play TTS audio
        st.audio(tts_audio, format="audio/wav",autoplay=True)
    else:
        st.error("Failed to generate response")

# =========================
# ANALYSIS BUTTONS
# =========================
st.divider()

if st.button("📝 Analyze Grammar"):
    with st.spinner("Analyzing conversation..."):
        analysis = model.analyze_grammar(st.session_state.responses['user'])
    if analysis:
        st.markdown("### 📘 Grammar Feedback")
        render_analysis(analysis) # render analysis results
    else:
        st.error("Grammar analysis failed")

# =========================
# SUMMARY BUTTONS
# =========================
st.sidebar.title("🧾 Session analysis")
with st.sidebar:
    if st.sidebar.button("📊 Session Summary") and analysis:
        with st.spinner("Summarizing session..."):
            feedbacks = model.get_grammar_feedback(analysis)
            summary= model.final_feedback(feedbacks)
        if summary:

            st.markdown("### 📊 Overall Feedback")
            ## Sidebar content
            st.sidebar.info("No analysis yet")
            # Metrics
            st.metric("🗣️ Total Turns", summary["total_turns"])
            st.metric("⚠️ Turns with Mistakes", summary["mistakes_turns"])
            st.metric("📈 Avg. Mistakes / Turn", f"{summary['avg_mistakes']:.2f}")

            st.divider()

            # Most common issue
            st.markdown("### 🧠 Most Common Issue")
            st.warning(
                summary["most_common_error"]
                .replace("_", " ")
                .title()
            )

            st.divider()

            # Mistake types (compact chips)
            st.markdown("### ⚠️ Error Types")

            for mistake in summary["mistakes"]:
                st.markdown(
                    f"""
                    <div style="
                        padding: 6px 10px;
                        margin-bottom: 6px;
                        border-radius: 8px;
                        background-color: #588ef8;
                        font-size: 0.85rem;
                    ">
                        • {mistake.replace('_', ' ').title()}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.divider()

            # Coach-style takeaway
            accuracy = 1 - summary["avg_mistakes"]

            st.markdown("### 🎯 Coach Tip")
            st.caption(
                f"Focus on **{summary['most_common_error'].replace('_', ' ')}** "
                "to improve faster."
            )

            st.progress(accuracy)
            st.caption(f"Accuracy Score: {int(accuracy * 100)}%")    
        else:
            st.error("Summary failed")
    else:
        st.info("No analysis yet")
# =========================
# HISTORY
# =========================
if st.session_state.responses:
    st.divider()
    st.markdown("### 🧾 Conversation History")
    for i, r in enumerate(st.session_state.responses['user'], 1):
        st.markdown(f"**Turn {i}:** {r}")