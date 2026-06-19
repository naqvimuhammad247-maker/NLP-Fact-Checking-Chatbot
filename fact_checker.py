import sys
from ddgs import DDGS
import ollama


def get_live_search_data(user_query, num_results=4):
    search_hits = []

    with DDGS() as search_engine:
        raw_data = search_engine.text(user_query, max_results=num_results)

        for item in raw_data:
            search_hits.append(
                {
                    "title": item.get("title", "No Title"),
                    "url": item.get("href", ""),
                    "text": item.get("body", "No description available."),
                }
            )

    return search_hits


def generate_llm_fact_check(query, sources):
    context_str = ""
    for idx, src in enumerate(sources, 1):
        context_str += f"Source #{idx}\nTitle: {src['title']}\nSnippet: {src['text']}\n\n"

    system_prompt = (
        "You are an NLP-based Fact-Checking Assistant. Analyze the user's claim using ONLY "
        "the provided web snippets. Synthesize a brief response and explicitly output a "
        "Confidence Score (High, Medium, or Low) based on source consensus."
    )

    user_prompt = f"Claim to verify: {query}\n\nRetrieved Context:\n{context_str}"

    try:
        response = ollama.chat(
            model="llama3",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"]
    except Exception as err:
        return f"Error: Local LLM failed ({err}). Check Ollama service status."


def main():
    print("--- Fact Checker Chatbot (type 'exit' to quit) ---\n")

    while True:
        try:
            user_claim = input("Search / Claim: ").strip()

            if not user_claim:
                continue

            if user_claim.lower() in ["exit", "quit", "q"]:
                break

            web_evidence = get_live_search_data(user_claim)

            if not web_evidence:
                print("No results found on the web.\n")
                continue

            print("\nFound sources:")
            for i, doc in enumerate(web_evidence, 1):
                print(f"[{i}] {doc['title']} ({doc['url']})")

            print("\nAI Verification Response:")
            ai_analysis = generate_llm_fact_check(user_claim, web_evidence)
            print(ai_analysis)
            print("-" * 30 + "\n")

        except (KeyboardInterrupt, EOFError):
            break


if __name__ == "__main__":
    main()