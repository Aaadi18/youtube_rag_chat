from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from ingest import extract_video_id, fetch_transcript, chunk_transcript

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

def get_vectorstore(video_id):
    return Chroma(
        collection_name=f"yt_{video_id}",
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )

def ensure_indexed(url):
    video_id = extract_video_id(url)
    vectorstore = get_vectorstore(video_id)

    if vectorstore.get(limit = 1)["ids"]:
        print("Video already indexed. Reusing existing data.")
    else:
        print("Extracting YouTube transcript...")
        transcript = fetch_transcript(video_id)
        print("Creating transcript chunks...")
        docs = chunk_transcript(transcript, video_id)
        print("Generating embeddings and storing in ChromaDB...")
        vectorstore.add_documents(
            documents=docs,
            ids=[f"{video_id}_{i}" for i in range(len(docs))]
        )

        print(f"Successfully indexed {len(docs)} chunks.")
    return video_id, vectorstore

prompt = ChatPromptTemplate.from_messages([
    ("system",
        """
        You are an AI assistant that answers questions
        about YouTube videos.

        Use ONLY the transcript excerpts provided below.

        Instructions:

        1. Answer accurately using the given transcript.
        2. Do not use external knowledge.
        3. Do not invent information.
        4. Include relevant timestamps in your answer.
        5. If multiple excerpts are relevant, combine them
           into a coherent explanation.
        6. If the answer is not available in the excerpts,
           reply with exactly: NOT_FOUND

        Timestamps are provided in seconds.
        Convert them into MM:SS format when mentioning them.
        """
    ),

    MessagesPlaceholder("chat_history"),
    ("human",
     "Transcript excerpts:\n{context}\n\nQuestion: {question}"),
])

llm = ChatGroq(model = "openai/gpt-oss-20b")

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a question rewriting assistant.

        Given the conversation history and the latest user question,
        rewrite the question into a standalone question.

        Rules:
        1. Resolve references using conversation history.
        2. Do not answer the question.
        3. Do not add information that the user did not provide.
        4. If the question is already standalone, return it unchanged.
        5. Return only the rewritten question.
        """
    ),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "{question}"),

])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

answer_chain = prompt | llm | StrOutputParser()

def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['start_time']}s] {d.page_content}" for d in docs
    )
def is_unanswered(answer):
    return "NOT_FOUND" in answer
def ask(question, video_id, vectorstore, chat_history):
    if chat_history:
        standalone = rewrite_chain.invoke(
            {"question": question, "chat_history": chat_history}
        )
    else:
        standalone = question
    retriever = vectorstore.as_retriever(search_kwargs = {"k": 5})
    docs = retriever.invoke(standalone)

    answer = answer_chain.invoke({
        "context": format_docs(docs),
        "question": question,
        "chat_history": chat_history,
    })
    return answer, docs, standalone