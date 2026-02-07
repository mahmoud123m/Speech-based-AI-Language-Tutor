import edge_tts
import time
import random
import re


def remove_emojis(text):
    # removes Unicode emojis
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # dingbats
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub(r'', text)
    
def remove_text_emotes(text):
    return re.sub(r'[:;=8][\-~]?[)DPO]', '', text)

def clean_for_tts(text):
    text = remove_emojis(text)
    text = remove_text_emotes(text)
    return text

async def text_to_speech_async(text, out_path="reply.wav"):
    time.sleep(random.uniform(0.4, 1.2))
    communicate = edge_tts.Communicate(
        text,
        voice="en-US-JennyNeural"  # very natural
    )
    await communicate.save(out_path)

async def text_to_speech(text, out_path="reply.wav"):
    text_clean = clean_for_tts(text)
    await text_to_speech_async(text_clean, out_path)
    return out_path