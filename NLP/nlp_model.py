import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import PromptTemplate
from langchain.llms.base import LLM
from langchain.chains import LLMChain
from collections import Counter
from typing import Any
import os
import random

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Load model and tokenizer
model=None
tokenizer=None
def model_upload():
    model_name="Qwen/Qwen3-4B-Instruct-2507"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    return model,tokenizer

def add_pauses(text):
    text = text.replace(".", "... ")
    text = text.replace(",", ", ")
    return text

def add_filler(text):
    FILLERS = ["hmm", "yeah", "okay", "let me think"]
    if random.random() < 0.3:
        return f"{random.choice(FILLERS)}, {text}"
    return text

@torch.inference_mode()
def generate_reply(user_text,conversation):
    global model, tokenizer
    if model is None:
        model, tokenizer = model_upload()

    history = "\n".join(conversation["user"][-4:])
    prompt=f"""history: {history}
    
    instrunctions: You are a friendly, calm, human-like conversation partner.
    You respond naturally, not formally.
    Keep the response short.
    Sometimes you use fillers like "hmm", "yeah", "okay".
    You pause briefly before answering.
    You do not overexplain unless asked.
    
    user: {user_text}
    """
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
        # enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=64,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.1,
        num_beams=1,
        do_sample=True,
        use_cache=True
    ).to('cuda')
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    
    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0
    
    # thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    
    reply = add_filler(content)
    reply = add_pauses(content)
    conversation["user"].append(f"User: {user_text}")
    conversation["assistant"].append(f"Assistant: {reply}")
    # print("thinking content:", thinking_content)
    return reply

#For Grammar Analysis
@torch.inference_mode()
def generate_grammar(prompt,max_length=500):

    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_length=max_length,
        temperature=0.8,
        top_p=0.9,
        num_beams=1,
        do_sample=True,
        use_cache=True
    ).to('cuda')
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    
    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0
    
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    return content

#For Summarization and Error Category Classification
@torch.inference_mode()
def generate_feedback(user_text):

    ERROR_CATEGORIES=['grammar', 'verb_tense', 'prepositions', 'word_order', 'article_usage', 'word_form', 'vocabulary_choice', 'fluency', 'none']
    
    prompt=f"""You are an English grammar classifier.

    Analyze the user's message.
    Choose ONLY ONE category from the list below that best represents the main mistake.
    If there is no mistake, return "none".

    Categories:
    {ERROR_CATEGORIES}

    User message:
    {user_text}

    Return ONLY the category name.
    """
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
        # enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=5,
        temperature=0.8,
        top_p=0.9,
        num_beams=1,
        do_sample=True,
        use_cache=True
    ).to('cuda')
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    
    try:
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0
        
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    
    if content not in ERROR_CATEGORIES:
            content = "grammar"
        
    return content

def OutPutParser_setup():
    response_schemas = [
        ResponseSchema(
            name="mistakes",
            description=(
                "List of grammar or language mistakes. "
                "Each item must include: original_text, corrected_text, explanation."
            )
        ),
        ResponseSchema(
            name="feedback",
            description="Short feedback about the user's language level and main issues."
        )
    ]

    output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
    format_instructions = output_parser.get_format_instructions()


    grammar_prompt = PromptTemplate(
        template="""
    You are an English grammar coach.

    Analyze the following conversation text.
    Identify grammar, vocabulary, or sentence structure mistakes.

    IMPORTANT RULES:
    - If there are NO mistakes, return an empty list for "mistakes"
    - You MUST ALWAYS include "feedback" and be short
    - Do NOT omit any required fields

    Conversation:
    {conversation}

    {format_instructions}
    """,
        input_variables=["conversation"],
        partial_variables={"format_instructions": format_instructions},
    )
    return grammar_prompt, output_parser

grammar_prompt, output_parser = OutPutParser_setup()

class CustomHFLLM(LLM):
    def _call(self, prompt: str, stop: Any = None) -> str:
        return generate_grammar(prompt, max_length=1000)
        
    @property
    def _llm_type(self) -> str:
        return "custom_huggingface"

llm = CustomHFLLM()
grammar_chain = LLMChain(
    llm=llm,
    prompt=grammar_prompt,
    output_parser=output_parser,
    verbose=False
)

def analyze_grammar(conversation_text):
    result=[]
    for i in conversation_text:
        final_chain = grammar_chain.invoke({
            "conversation": i
        })
        result.append(final_chain)
    return result

def get_grammar_feedback(analysis_results):
    result = []
    for turn in analysis_results:
        feedback_text = turn.get("text", {}).get("feedback")
        if feedback_text:
            result.append(generate_feedback(feedback_text))
    return result

def final_feedback(session_errors_history):
    errors = [e for e in session_errors_history if e != "none"]
    total_turns = len(session_errors_history)
    return {
        "total_turns": total_turns,
        "mistakes_turns":len(errors),
        "mistakes": set(errors),
        "avg_mistakes": len(errors) / total_turns if total_turns else 0,
        "most_common_error": Counter(errors).most_common(1)[0][0] if errors else "none"
    }
    