# Development of a PDF-Based Intelligent Question-Answering System Using LangChain

## AIM

To develop a document-based question-answering system using LangChain that can read information from a PDF file, identify relevant content based on user queries, and generate accurate responses with the help of a Large Language Model (LLM).

## PROBLEM STATEMENT

Reading and searching through lengthy PDF documents manually can be time-consuming. The objective of this experiment is to build an intelligent chatbot that allows users to interact with a PDF document through natural-language questions.

The application retrieves relevant portions of the uploaded document and provides them as context to an LLM, which generates answers based on the retrieved information.

## TECHNOLOGIES AND TOOLS USED

1. **Python** – Programming language.
2. **LangChain** – Framework for building LLM applications.
3. **Hugging Face Sentence Transformers** – Converts text into numerical representations using a local embedding model.
4. **all-MiniLM-L6-v2** – Embedding model used to generate 384-dimensional vectors.
5. **GPT-4o-mini** – Language model for generating answers.
6. **ChromaDB** – Vector database for storing document embeddings.
7. **PyPDF** – PDF text extraction.
8. **Jupyter Notebook** – Development and execution environment.

## SYSTEM ARCHITECTURE

```text
          PDF Document
                |
                v
        PDF Text Extraction
                |
                v
         Text Segmentation
                |
                v
         Document Chunks
                |
                v
       Generate Embeddings
      (Hugging Face Model)
                |
                v
             ChromaDB
                |
                v
         Similarity Search
                |
                v
       Relevant Text Chunks
                |
                v
           GPT-4o-mini
                |
                v
         Generated Answer
```

## DESIGN AND IMPLEMENTATION

### Step 1: Install and Import the Required Libraries

The required Python libraries are installed and imported to support PDF processing, text splitting, embedding generation, vector storage, and language model integration.

```python
%pip install pypdf langchain-community langchain-text-splitters
%pip install torch transformers sentence-transformers langchain-huggingface
%pip install chromadb langchain-chroma
%pip install langchain-openai
```

```python
import sys
import torch
import transformers
import sentence_transformers

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

print("All required libraries imported successfully!")
```

### Step 2: Load the PDF Document

The PyPDFLoader component of LangChain is used to read the selected PDF document. It extracts the textual content and organizes it into document objects containing page information and extracted text.

```python
pdf_path = "javanotes7-linked.pdf"

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print("PDF loaded successfully!")
print("Total pages:", len(documents))
```

### Step 3: Examine the Extracted Content

The extracted content is examined to verify whether the PDF text has been successfully loaded.

```python
print("Length of extracted text:",
      len(documents[0].page_content))

print("\nExtracted content:")
print(documents[0].page_content[:1000])
```

### Step 4: Split the Document into Smaller Chunks

The extracted content is separated into smaller sections using RecursiveCharacterTextSplitter.

The experiment uses a chunk size of 1000 characters with an overlap of 200 characters. This helps maintain the continuity of information between neighbouring chunks.

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Text splitting completed!")
print("Total pages:", len(documents))
print("Total chunks:", len(chunks))
```

To examine a chunk and its metadata:

```python
print("First chunk:")
print(chunks[0].page_content)

print("\nMetadata:")
print(chunks[0].metadata)
```

### Step 5: Initialize the Embedding Model

The Hugging Face Sentence Transformers model `all-MiniLM-L6-v2` is used to convert each text chunk into a 384-dimensional numerical vector.

The model runs locally on the CPU and does not require OpenAI embedding API credits.

```python
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("Embedding model loaded successfully!")
```

To test the embedding model:

```python
test_embedding = embeddings.embed_query(
    "Java is an object-oriented programming language."
)

print("Embedding generated successfully!")
print("Vector dimensions:", len(test_embedding))
print("First 10 values:", test_embedding[:10])
```

### Step 6: Create the Chroma Vector Database

The generated embeddings and their corresponding document chunks are stored in ChromaDB. This enables efficient retrieval of information based on semantic similarity.

```python
import chromadb
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="java_programming"
)

print("Vector database created successfully!")
print("Total chunks stored:", vectorstore._collection.count())
```

### Step 7: Configure the Document Retriever

A retriever is created using the vector database. It searches the stored embeddings and returns the four document chunks that are most relevant to the user's question.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

print("Retriever created successfully!")
```

### Step 8: Retrieve Information Relevant to a Question

A sample question is submitted to the retriever. It identifies and returns the most relevant sections from the PDF document.

```python
query = "What is object-oriented programming in Java?"

retrieved_docs = retriever.invoke(query)

print("Number of relevant chunks:", len(retrieved_docs))

for i, doc in enumerate(retrieved_docs):
    print(f"\n--- Retrieved Chunk {i+1} ---")
    print("Page:", doc.metadata.get("page_label"))
    print(doc.page_content[:500])
```

### Step 9: Prepare the Retrieved Context

The retrieved document sections are combined into a single context string. The source page number is also included to maintain document traceability.

```python
context = "\n\n".join(
    [
        f"Source page: {doc.metadata.get('page_label')}\n{doc.page_content}"
        for doc in retrieved_docs
    ]
)

print(context)

print("\nContext prepared successfully!")
print("Context length:", len(context), "characters")
```

### Step 10: Initialize the Language Model

GPT-4o-mini is initialized using the LangChain ChatOpenAI integration. It is responsible for generating meaningful answers using the retrieved context.

```python
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

print("OpenAI model initialized successfully!")
```

### Step 11: Test the Language Model

The language model is tested with a simple question to verify its connection and response-generation capability.

```python
response = llm.invoke(
    "Explain Java in one sentence."
)

print(response.content)
```

### Step 12: Create the RAG Prompt

A prompt is created to instruct the language model to answer questions using only the information retrieved from the Java programming textbook.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
You are a helpful Java programming assistant.

Answer the question using ONLY the following context
retrieved from the Java programming textbook.

If the answer is not available in the context,
say: "I could not find the answer in the provided PDF."

Always mention the source page number.

Context:
{context}

Question:
{question}

Answer:
""")

print("RAG prompt created successfully!")
```

### Step 13: Develop the Question-Answering Function

A function named `ask_question()` is developed to combine document retrieval, context preparation, prompt formatting, and LLM response generation into a single workflow.

```python
def ask_question(question):

    # Step 1: Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)

    # Step 2: Prepare context
    context = "\n\n".join(
        [
            f"Source page: {doc.metadata.get('page_label')}\n{doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    # Step 3: Create the prompt
    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    # Step 4: Send prompt to OpenAI
    response = llm.invoke(formatted_prompt)

    # Step 5: Return the generated answer
    return response.content
```

### Step 14: Generate the Answer Using Retrieved Context

A question is submitted to the `ask_question()` function. The system retrieves relevant information from the PDF and generates an answer using GPT-4o-mini.

```python
question = "What is object-oriented programming in Java?"

answer = ask_question(question)

print("Question:", question)
print("\nAnswer:", answer)
```

## OUTPUT

**Input Question:**

What is object-oriented programming in Java?

**Generated Response:**

Object-Oriented Programming (OOP) in Java is an approach to the design and implementation of computer programs where classes and objects are created to represent concepts and entities along with their interactions. OOP encourages programmers to produce generalized software components that can be reused across various programming projects. It allows for the modeling of real or abstract entities in the problem domain, making program design more natural and easier to understand. Java, as an object-oriented programming language, includes features that actively support OOP, distinguishing it from standard programming languages.

**Source Page:** 189

<img width="808" height="91" alt="image" src="https://github.com/user-attachments/assets/d4e835d4-e27d-4ed8-b787-b9e7183f78b5" />


<img width="804" height="125" alt="image" src="https://github.com/user-attachments/assets/a9957a39-31c4-43b2-b924-b8b9b0a93183" />


## RESULT

A PDF-based intelligent question-answering system was successfully developed using LangChain, Hugging Face Sentence Transformers, ChromaDB, and OpenAI GPT-4o-mini.

The application extracts information from a 755-page PDF document, divides the content into manageable chunks, generates 384-dimensional semantic embeddings, and stores them in ChromaDB.

When a user submits a question, the retriever identifies the four most relevant document sections and supplies them as context to GPT-4o-mini, which generates a context-based response.

Thus, the experiment demonstrates how Retrieval-Augmented Generation (RAG) can be used to build an intelligent document-based question-answering system that makes information retrieval from lengthy PDF documents easier and more efficient.
