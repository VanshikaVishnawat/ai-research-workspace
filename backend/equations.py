from backend.llm import generate_answer

def explain_equation(chunks, equation_text):
    """
    Explains a given equation or mathematical expression
    using only the paper context.
    """
    instruction = (
        "Explain the following equation in simple terms. "
        "Describe what each variable represents and the intuition behind it.\n\n"
        f"Equation:\n{equation_text}"
    )
    return generate_answer(chunks, instruction)
