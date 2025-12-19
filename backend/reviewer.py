from backend.llm import generate_answer

def reviewer_feedback(chunks, review_type):
    """
    Generates reviewer-style feedback based on the paper.
    """
    prompts = {
        "strengths": "List the main strengths of this research paper.",
        "weaknesses": "Identify the weaknesses or gaps in this paper.",
        "limitations": "What limitations does this study have?",
        "future_work": "Suggest possible future research directions."
    }

    return generate_answer(chunks, prompts[review_type])
