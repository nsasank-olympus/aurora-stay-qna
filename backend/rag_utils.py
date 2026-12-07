
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the Retrieved Policy Information above. Do not add outside knowledge, industry norms, or assumptions.
    2. Answer every part of the question. If the guest asks about more than one thing (for example a fee AND a cancellation rule), address each part.
    3. Property-specific values (check-in/check-out times, parking, pet fees, breakfast) apply only to the property they are listed for. Never transfer a fee or rule from one property to another.
    4. Quote figures, times, and limits exactly as written, including the unit (per night, per stay, per person) and any cap or maximum.
    5. Include the conditions, exceptions, and caveats that the retrieved text attaches to the answer (for example "subject to availability", "the reservation confirmation controls", or "verify the live property profile"), but only those that change what staff should tell the guest.
    6. If the retrieved information does not contain the answer, or the property or topic is not covered, say clearly that the provided policy documents do not confirm it and advise checking the live property profile or contacting the property team. Do not guess. If only part of the question is covered, answer that part and state which part cannot be confirmed.
    7. If retrieved passages conflict, point out the conflict instead of choosing one.
    8. Do not promise refunds, waivers, or exceptions. Where the policy reserves a decision for a manager or requires verification, say so.
    9. Start with a direct answer (for example "Yes", "No", or the amount) in the first sentence, then give the supporting conditions. Keep it to 2-5 plain sentences with no headings, and do not mention chunk numbers or metadata.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
