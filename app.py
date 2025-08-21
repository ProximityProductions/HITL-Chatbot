import gradio as gr
from utils import get_ai_response, save_correction, build_knowledge_base, text_to_speech,append_log
import speech_recognition as sr
from io import BytesIO
import numpy as np
import soundfile as sf



def audio_to_text(audio_file):
    r = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio = r.record(source)
    try:
        return r.recognize_google(audio)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        return "Speech service not available"

# Load knowledge base + corrections
faq_df, corr_map = build_knowledge_base()

status_box = gr.Textbox(label="Status", value="", interactive=False)


def chat_with_ai(user_input, recognized_audio):
    print("DEBUG: Received user_input:", user_input)
    print("DEBUG: Received recognized_audio:", recognized_audio)

    # If user typed something, use it
    if user_input.strip():
        user_input_final = user_input
        print("DEBUG: Using typed input:", user_input_final)

    # Else use mic input
    elif recognized_audio:
        print("DEBUG: Processing audio file...")
        r = sr.Recognizer()
        try:
            with sr.AudioFile(recognized_audio) as source:
                audio_data = r.record(source)
                try:
                    user_input_final = r.recognize_google(audio_data)
                    print("DEBUG: Recognized audio text:", user_input_final)
                except sr.UnknownValueError:
                    print("DEBUG: Could not understand audio")
                    return "Sorry, I could not understand the audio.", None
                except sr.RequestError as e:
                    print("DEBUG: Google API error:", e)
                    return f"API error: {e}", None
        except Exception as e:
            print("DEBUG: Failed to process audio file:", e)
            return f"Error processing audio: {e}", None

    else:
        print("DEBUG: No input provided")
        return "Please type or speak your question.", None

    # Get AI response
    response = get_ai_response(user_input_final, faq_df, corr_map)
    print("DEBUG: AI response:", response)

    # Convert to speech
    audio_path = text_to_speech(response)
    print("DEBUG: Audio file created at:", audio_path)

    append_log(user_input_final, response, correct=None, correction=None)

    return response, audio_path



# Function for feedback
def handle_feedback(user_input, ai_output, feedback, correction):
    if feedback == "Wrong" and correction.strip():
        save_correction(user_input, correction)
        global faq_df, corr_map
        faq_df, corr_map = build_knowledge_base()  # reload
        append_log(user_input, ai_output, correct=False, correction=correction)
        return "✅ Correction saved!"
    else:
        append_log(user_input, ai_output, correct=True, correction=None)
        return "Thanks for your feedback!"

# Build Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# 🎙️ Human-in-the-Loop Voice AI Chatbot")

    with gr.Row():
        recognized_audio = gr.Audio( type="filepath", label="Record your question")
        text_in = gr.Textbox(label="Or type your question")

    ai_out = gr.Textbox(label="AI Response")
    audio_out = gr.Audio(label="AI Voice Output", type="filepath")

    with gr.Row():
        feedback_dropdown = gr.Dropdown(["Correct", "Wrong"], label="Was AI correct?")
        correction_box = gr.Textbox(label="If wrong, provide the correct answer")
        feedback_msg = gr.Textbox(label="Feedback Status")

    # Buttons
    submit_btn = gr.Button("Ask AI")
    feedback_btn = gr.Button("Submit Feedback")

    # Event: Ask AI (voice or text)
    submit_btn.click(
        fn=chat_with_ai,
        inputs=[text_in, recognized_audio],  # text + audio
        outputs=[ai_out, audio_out]
    )
    # Event: Feedback & correction
    feedback_btn.click(
        fn=handle_feedback,
        inputs=[text_in, ai_out, feedback_dropdown, correction_box],
        outputs=feedback_msg
    )

demo.launch()
