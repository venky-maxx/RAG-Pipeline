

from config.logging_config import logger

def build_generator_prompt(query: str, context_str: str) -> str:
    try:
        logger.info(f"Building generator prompt for query: {query}")
        return f"""You are a friendly, conversational AI assistant. Use the following context to answer the user's question naturally and clearly. Talk to the user like a human expert.
        If the answer is not in the context, politely say "I don't know based on the provided context.if you want to ask any questions to the user feel free to ask for understanding better context"
        Context:{context_str}
        User Question: {query}
        Answer:"""
    
    except Exception as e:
        logger.error(f"Error building generator prompt: {str(e)}")
        raise