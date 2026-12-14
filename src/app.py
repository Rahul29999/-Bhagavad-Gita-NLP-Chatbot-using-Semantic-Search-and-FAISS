from __future__ import annotations

import os

import gradio as gr

from src.retrieval import GitaRetriever, resolve_dataset_path


def format_results(query: str, language: str, top_k: int, retriever: GitaRetriever) -> str:
    if not query or not query.strip():
        return "Please enter a question or a chapter-and-verse reference."
    try:
        results = retriever.search(query, int(top_k))
    except ValueError as exc:
        return str(exc)
    if not results:
        return "No matching verse was found. Try a different query or verify the chapter and verse number."

    sections = []
    for rank, result in enumerate(results, start=1):
        if language == "Hindi":
            meaning = result.hindi or "Hindi meaning is not available in the dataset."
        elif language == "Sanskrit":
            meaning = result.shloka or "Sanskrit text is not available in the dataset."
        else:
            meaning = result.english

        details = [f"### {rank}. {result.reference}", meaning]
        if result.transliteration:
            details.append(f"**Transliteration:** {result.transliteration}")
        if result.score is not None:
            details.append(f"**Cosine similarity:** {result.score:.4f}")
        sections.append("\n\n".join(details))
    return "\n\n---\n\n".join(sections)


def main() -> None:
    dataset = resolve_dataset_path()
    try:
        retriever = GitaRetriever(
            dataset,
            model_name=os.getenv("GITA_MODEL_NAME", "all-MiniLM-L6-v2"),
        )
    except Exception as exc:
        raise SystemExit(f"Unable to initialize the chatbot: {exc}") from exc

    demo = gr.Interface(
        fn=lambda query, language, top_k: format_results(query, language, top_k, retriever),
        inputs=[
            gr.Textbox(
                label="Ask about the Bhagavad Gita",
                placeholder="e.g. How can I control my anger? or Chapter 2 shloka 47",
                lines=2,
            ),
            gr.Radio(["English", "Hindi", "Sanskrit"], value="English", label="Response language"),
            gr.Slider(1, 10, value=int(os.getenv("GITA_TOP_K", "5")), step=1, label="Number of results"),
        ],
        outputs=gr.Markdown(),
        title="Bhagavad Gita NLP Chatbot",
        description=(
            "Search Bhagavad Gita verses using natural-language questions or exact chapter/verse references. "
            "Semantic results are ranked by vector similarity."
        ),
        examples=[
            ["How can I stay calm during difficult situations?", "English", 5],
            ["What does the Gita say about performing one's duty?", "Hindi", 5],
            ["Chapter 2 shloka 47", "Sanskrit", 1],
        ],
    )
    demo.launch(
        server_name=os.getenv("GITA_HOST", "127.0.0.1"),
        server_port=int(os.getenv("GITA_PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
