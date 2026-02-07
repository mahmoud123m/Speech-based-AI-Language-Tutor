import whisper

def speech_to_text(audio_path,lang="en"):
    model = whisper.load_model("base",device="cpu")  # or "tiny" for faster
    result = model.transcribe(
        audio_path,
        fp16=True,      # GPU acceleration
        language=lang   
    )
    result= result["text"].strip()

    return result