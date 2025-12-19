from backend.llm import generate_answer

def summarize_section(chunks, section_name):
    """
    Generates a concise summary for a specific section of the paper.
    """
    instruction = (
        f"Summarize the {section_name} section of this research paper "
        f"in clear academic language. Keep it concise and factual."
    )
    return generate_answer(chunks, instruction)
