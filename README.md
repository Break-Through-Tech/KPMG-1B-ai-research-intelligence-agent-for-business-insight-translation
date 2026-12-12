# AI Research Intelligence Agent for Business Insight Translation

**KPMG × Break Through Tech AI Studio | Fall 2026**

## Overview

AI research is growing quickly, but turning technical papers into useful business insights can take a significant amount of time.

Our team built an **AI Research Intelligence Agent** that helps users search relevant AI research, understand the key findings, and translate those findings into clear business implications with citations back to the original sources.

The final system combines:

- arXiv research ingestion
- text preprocessing and chunking
- semantic search using embeddings
- ChromaDB vector retrieval
- retrieval-augmented generation (RAG)
- Google Gemini
- grounded business insight generation
- citation validation
- Streamlit user interface
- automated and end-to-end testing

The goal is simple:

> Make AI research easier to understand and more useful for business decision-making without losing connection to the original evidence.

---

## Problem

Technical AI research is often difficult and time-consuming to review.

A business stakeholder may not need every mathematical or implementation detail from a paper. Instead, they may want to know:

- What did the research find?
- Why does it matter?
- Could this help reduce cost or improve a workflow?
- What are the possible business implications?
- What evidence supports the answer?
- Is there enough information to answer the question confidently?

Our project focuses on bridging that gap between **AI research** and **business understanding**.

---

## Our Solution

A user enters a business or AI-related research question through the Streamlit application.

The system then:

1. Searches the research collection.
2. Retrieves the most relevant papers and passages.
3. Expands the retrieved context when needed.
4. Sends the grounded research context to Gemini.
5. Generates a plain-language research finding.
6. Separates the research finding from the business implication.
7. Provides citations and links to the original research.
8. Refuses unsupported questions when the available evidence is not sufficient.

This allows users to move from a broad business question to research-backed insights in a single workflow.

---

## Key Features

### Research Question Interface

Users can enter questions directly through the Streamlit application.

Example:

```text
How can companies reduce the cost of using AI models?
```

The system retrieves research related to the question and produces structured results.

---

### Grounded Research Findings

The generation model is instructed to use only the retrieved research context.

The goal is to reduce unsupported claims and keep the response connected to actual evidence.

---

### Business Implications

The application separates:

- **Research Finding**
- **Business Implication**

This makes it easier for users to understand both what the research says and why it may matter in a business setting.

---

### Citations and Source Links

Each supported answer includes citations to the retrieved research.

Users can also open the associated arXiv paper directly from the application.

---

### Unsupported Question Handling

The agent does not try to answer every question.

If the retrieved research does not contain enough evidence, the system clearly tells the user that the available sources cannot support the answer.

For example, questions about unrelated legal or regulatory topics are refused rather than answered using unsupported information.

---

### Saved Insights

Users can save useful research results inside the application for later review.

---

### Research History

The application stores previously asked questions during the session.

Opening an item from History restores both the question and its previous result.

---

### Evaluation View

The application also includes an evaluation section that helps track how the system responds to supported and unsupported research questions.

---

## System Architecture

```text
              arXiv Research
                    │
                    ▼
             Data Ingestion
                    │
                    ▼
               Preprocessing
                    │
                    ▼
            Text Chunk Creation
                    │
                    ▼
          Sentence Transformer
               Embeddings
                    │
                    ▼
                ChromaDB
                    │
                    ▼
             User Question
                    │
                    ▼
          Semantic Retrieval
                    │
                    ▼
          Neighbor Context
              Expansion
                    │
                    ▼
                 Gemini
                    │
                    ▼
        ┌───────────────────────┐
        │   Research Finding    │
        │ Business Implication  │
        │      Citations        │
        └───────────────────────┘
                    │
                    ▼
             Streamlit UI
```

In short:

```text
Research → Preprocessing → Embeddings → Retrieval → Gemini → Business Insight
```

---

## Research Data

The final Streamlit workflow uses a targeted arXiv research collection focused on topics relevant to modern AI systems and business applications.

Examples include:

- AI agents and agentic AI
- retrieval-augmented generation
- model routing
- inference efficiency
- AI evaluation
- workflow automation
- enterprise AI

For the final research collection:

```text
100 arXiv papers
150 processed chunks
```

The arXiv workflow primarily uses paper metadata and abstracts for the research collection.

The project also contains an earlier study workflow based on the five research PDFs supplied for the project. That workflow was used extensively during retrieval and generation evaluation.

---

## Data Preparation

The preprocessing pipeline:

1. Loads the research records.
2. Cleans unnecessary whitespace.
3. Splits research text into overlapping chunks.
4. Preserves paper metadata.
5. Saves the processed records for retrieval.

Current chunk configuration:

```text
Chunk size: 200 words
Overlap: 40 words
```

The final arXiv processed dataset is stored at:

```text
data/processed/arxiv_chunks.jsonl
```

---

## Retrieval

The system uses:

- **Sentence Transformers**
- `all-MiniLM-L6-v2`
- **ChromaDB**

Each research chunk is converted into an embedding.

When a user submits a question, the same embedding model converts the question into a vector and searches for semantically similar research.

The retriever selects the strongest matching passage from the top relevant papers.

---

## Context Expansion

During testing, we found that retrieving the correct paper did not always mean the model had enough context to answer the question well.

To improve this, we added neighboring context around retrieved chunks:

```text
previous chunk
+
retrieved chunk
+
next chunk
```

This gives Gemini more context without changing the original retrieval ranking.

---

## Grounded Generation

The retrieved research context is sent to Gemini with instructions to:

- use only the provided research,
- avoid unsupported claims,
- cite supporting papers,
- clearly separate findings from business implications,
- identify missing evidence,
- and refuse questions that cannot be supported.

The system also validates generated citations against the papers returned by retrieval.

---

## Streamlit User Interface

The final project includes a custom Streamlit interface with the following sections:

```text
Home
Research
Saved Insights
History
Evaluation
About
```

The interface includes:

- sidebar navigation
- research question submission
- Enter-key submission
- structured research findings
- business implications
- citation links
- research source information
- saved insights
- history restoration
- evaluation information
- project branding

The interface was designed to keep the research workflow simple for both technical and non-technical users.

---

## Testing and Evaluation

### Automated Tests

The final test suite currently reports:

```text
43 passed
1 skipped
```

The tests cover areas including:

- preprocessing
- retrieval
- generation
- citation handling
- unsupported questions
- Gemini response parsing
- API retry behavior
- research context handling
- application workflow behavior

---

## Retrieval Evaluation

The earlier five-study evaluation achieved:

| Metric | Result |
|---|---:|
| Recall@3 | **1.00** |
| Top-1 Accuracy | **1.00** |
| Mean Reciprocal Rank | **1.00** |
| Queries Passed | **15 / 15** |

These results represent performance on the known five-paper evaluation set and should not be interpreted as guaranteed performance across all research topics.

---

## End-to-End Evaluation

Representative business questions were evaluated using:

- relevance
- accuracy
- completeness

The project also included unsupported-question testing.

One example involved asking about U.S. banking regulations. Because the retrieved AI research did not contain the required regulatory evidence, the system correctly reported that the available sources could not support the answer.

This behavior is important because the goal is not only to generate useful answers, but also to recognize when a reliable answer cannot be produced.

---

## Example Workflow

### Question

```text
How can companies reduce the cost of using AI models?
```

### Research Finding

The system may identify research showing that model routing, smaller models, or system-level optimization can reduce inference cost while maintaining useful performance.

### Business Implication

A company may not need to use its most expensive model for every request. Different models or routing strategies could be used depending on task complexity and performance requirements.

### Evidence

The response includes citations and links to the supporting research so users can inspect the original source.

---

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python |
| Interface | Streamlit |
| Research Source | arXiv |
| PDF Processing | pypdf |
| Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Generation | Google Gemini |
| RAG Framework | Custom Python pipeline |
| Environment Variables | python-dotenv |
| Testing | pytest |
| Exploration | JupyterLab |
| Version Control | Git / GitHub |

---

## Team

| Team Member | GitHub | Main Contributions |
|---|---|---|
| **Mandeep Khatri** | `@Mandeep-Khatri` | RAG pipeline development, arXiv exploration, ingestion and preprocessing, Streamlit UI development, end-to-end testing, context improvements, workflow evaluation, and deployment preparation |
| **Darren Chen** | `@DaruneChen` | Grounded summarization, citation verification, Gemini integration, generation testing, and prompt improvements |
| **Owen Huang** | `@0-owen` | Retrieval optimization, study pipeline improvements, UI refinement, prompt support, and evaluation testing |

The project was developed collaboratively, with each component integrated into one final research-to-business workflow.

---

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/KPMG-1B-ai-research-intelligence-agent-for-business-insight-translation.git
```

```bash
cd KPMG-1B-ai-research-intelligence-agent-for-business-insight-translation
```

---

### 2. Create a virtual environment

Python **3.11** is recommended for the verified dependency configuration.

```bash
python3 -m venv .venv
```

For Bash or Zsh:

```bash
source .venv/bin/activate
```

For Fish:

```fish
source .venv/bin/activate.fish
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure Gemini

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Optional:

```text
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit the `.env` file or API key to GitHub.

---

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Then open the local Streamlit address shown in the terminal.

---

## Regenerating the arXiv Dataset

The final processed research collection is included for deployment.

If the research collection needs to be regenerated:

```bash
python src/preprocessing.py --dataset arxiv
```

This retrieves the targeted arXiv collection, processes the research records, and writes:

```text
data/processed/arxiv_chunks.jsonl
```

---

## Run Tests

```bash
python -m pytest -q
```

Current final result:

```text
43 passed, 1 skipped
```

---

## Repository Structure

```text
.
├── .streamlit/
│   └── config.toml
│
├── app.py
│
├── data/
│   ├── processed/
│   │   └── arxiv_chunks.jsonl
│   └── raw/
│
├── docs/
│   ├── business_insight_prompting.md
│   ├── end_to_end_evaluation.md
│   ├── evaluation_rubric.md
│   ├── n1_prompt_relevance_evaluation.md
│   └── n3_user_testing.md
│
├── notebooks/
│   └── 01_arxiv_data_exploration.ipynb
│
├── src/
│   ├── ingestion.py
│   ├── preprocessing.py
│   ├── retrieval.py
│   ├── generation.py
│   └── evaluation.py
│
├── static/
│   ├── icons/
│   ├── kpmg-logo.png
│   └── btt-watermark.png
│
├── tests/
├── constraints.txt
├── requirements.txt
└── README.md
```

---

## Deployment

The final application is designed for deployment on **Streamlit Community Cloud**.

Deployment configuration:

```text
Main file: app.py
Python: 3.11
```

The following secret must be configured in Streamlit Community Cloud:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

Optional:

```toml
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

The API key must be stored in Streamlit Secrets and should never be committed to the repository.

### Live Application

The public Streamlit application link will be added here after final deployment.

---

## Final Project Outcomes

By the end of the project, our team developed a working system that can:

- search relevant AI research,
- retrieve useful evidence,
- generate grounded research summaries,
- translate technical findings into business implications,
- provide traceable citations,
- identify unsupported questions,
- preserve research history and saved insights,
- and provide the workflow through an interactive Streamlit interface.

The project demonstrates how retrieval-augmented generation can help reduce the gap between rapidly evolving AI research and practical business understanding.

---

## Limitations

This project is a research prototype and not a production enterprise system.

Current limitations include:

- the live research collection contains a limited subset of arXiv research,
- most arXiv exploration records use metadata and abstracts rather than automatically extracted full-paper text,
- retrieval performance may change as the research collection grows,
- citation validation confirms that cited papers were retrieved but does not provide full sentence-level factual verification,
- business implications remain interpretations and should not be treated as guaranteed financial or operational outcomes,
- answers depend on the quality and scope of the retrieved research,
- and external legal, regulatory, financial, or market questions require appropriate domain-specific sources.

These limitations are intentionally documented so users understand both the strengths and boundaries of the system.

---

## What We Learned

Throughout the project, we learned that building a useful research agent requires more than connecting an LLM to a search system.

Important lessons included:

- retrieval quality depends heavily on preprocessing and context,
- the correct paper may still need additional surrounding context,
- citations are essential for research-based AI systems,
- business implications must be separated from research findings,
- unsupported questions should be handled clearly instead of guessed,
- session state and caching are important when building interactive Streamlit applications,
- and user experience matters when presenting technical research to non-technical users.

---

## Acknowledgements

This project was developed through the **Break Through Tech AI Studio** in collaboration with **KPMG**.

We would like to thank:

- **Christopher Jambor** — KPMG Challenge Advisor
- **Alexandra Ladyzhensky** — AI Studio Coach
- **Break Through Tech AI Studio**
- **KPMG**

Their feedback helped guide the project from an early research pipeline into a complete research-to-business intelligence application.

---

## Project Status

**Final AI Studio Project — Fall 2026**

The primary development, testing, user interface, evaluation, documentation, and final presentation stages have been completed.

Final Streamlit deployment is being prepared as part of the project delivery package.