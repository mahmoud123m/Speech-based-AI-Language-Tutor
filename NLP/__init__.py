# Expose main functions for NLP
from .nlp_model import generate_reply, analyze_grammar, get_grammar_feedback, final_feedback

__all__ = [
    "generate_reply",
    "analyze_grammar",
    "get_grammar_feedback",
    "final_feedback"
]
