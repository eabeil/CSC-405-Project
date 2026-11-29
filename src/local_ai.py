from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langsmith import tracing_context


MODEL_NAME = "qwen3.5:9b"
OLLAMA_URL = "http://127.0.0.1:11434"

REPORT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You help explain a Premier League data science report. Use the supplied "
        "evidence for factual claims about the project. If a result is missing, "
        "say so. Distinguish observations, statistical inference, and model "
        "performance. Give a clear answer in at most four short sentences.",
    ),
    ("human", "Computed report evidence\n{evidence}\n\nQuestion\n{question}"),
])


def ask_report_question(question: str, evidence: str) -> str:

    question = question.strip()
    if not question:
        raise ValueError("Enter a question about the report.")

    model = ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
        num_predict=240,
        client_kwargs={"timeout": 60.0, "trust_env": False, "follow_redirects": False},
    )
    chain = REPORT_PROMPT | model | StrOutputParser()
    with tracing_context(enabled=False):
        answer = chain.invoke({"question": question, "evidence": evidence}).strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")
    return answer
