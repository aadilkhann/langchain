### Part 1: Comprehensive Notes (Markdown)

# LangChain V1 Updated Crash Course Notes

## 1. Environment Setup & Installation
**UV Package Manager:**
*   The tutorial recommends using the **UV package manager** (written in Rust) for faster Python package management,.
*   **Installation:**
    *   Mac/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`.
    *   Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`.
*   **Project Initialization:**
    *   Initialize project: `uv init`.
    *   Create virtual environment: `uv venv`.
    *   Activate environment: `source .venv/bin/activate` (Mac/Linux) or `.venv\Scripts\activate` (Windows).
*   **Library Installation:**
    *   Command: `uv add <library_name>` or `uv add -r requirements.txt`,.
    *   Key Libraries: `langchain`, `langchain-community`, `langchain-openai`, `langchain-groq`, `python-dotenv`, `langchain-google-genai`.

## 2. Basic Agents
*   **Concept:** An agent allows an LLM to decide which tools to call to answer a query, specifically to bridge the gap between training data cutoff and real-time data,.
*   **Flow:** Input -> LLM -> Decision (Route to Tool) -> Tool Execution (Context) -> LLM -> Output.
*   **Creation:**
    *   Use `create_agent` passing the model and tools.
    *   Requires a list of messages (e.g., `messages=[{"role": "user", "content": "..."}]`).

## 3. Model Integration
The video demonstrates integrating three major providers using `init_chat_model` or specific classes.
*   **OpenAI:** Uses `ChatOpenAI` or `init_chat_model("gpt-4o", model_provider="openai")`,.
*   **Google Gemini:** Uses `ChatGoogleGenerativeAI` or `init_chat_model` with `google_genai`,.
*   **Groq:** Uses `ChatGroq` or `init_chat_model` with `groq`,.

## 4. Streaming and Batching
*   **Streaming:**
    *   Improves user experience by displaying output chunks as they are generated rather than waiting for the full response.
    *   Method: `model.stream(input)` returns an iterator.
*   **Batching:**
    *   Processes multiple independent requests in parallel to improve performance.
    *   Method: `model.batch([input1, input2])`.
    *   Can set `max_concurrency` config.

## 5. Tools Definition
*   **Creation:** Use the `@tool` decorator on a Python function.
*   **Docstrings:** Crucial for the LLM to understand *when* to use the tool and what the arguments mean.
*   **Binding:** Use `model.bind_tools([tool_function])` to attach tools to the LLM.

## 6. Messages
LangChain uses specific message objects to manage conversation history.
*   **SystemMessage:** Instructions on how the AI should behave (e.g., "You are a poetry expert").
*   **HumanMessage:** User input.
*   **AIMessage:** Response from the model.
*   **ToolMessage:** The output/result from a tool call.

## 7. Structured Output
Techniques to force the LLM to return data in a specific schema.
1.  **Pydantic:**
    *   Provides runtime validation, field descriptions, and nested structures.
    *   Use `model.with_structured_output(PydanticClass)`.
2.  **TypedDict:**
    *   Python built-in, no runtime validation (useful for speed/simplicity).
    *   Use `model.with_structured_output(TypedDictClass)`.
3.  **DataClasses:**
    *   Python standard data classes, works similarly to Pydantic for schema definition,.

## 8. Middleware
Middleware provides hooks to control agent behavior (logging, modifying prompts, rate limiting, etc.),.

*   **Summarization Middleware:**
    *   Automatically compresses conversation history when it hits a limit (message count or token count).
    *   Triggers: Message count (e.g., > 10 messages) or Token count (e.g., > 550 tokens),.
*   **Human-in-the-Loop:**
    *   Pauses execution for critical tasks (e.g., financial transactions, sending emails).
    *   **Interrupts:** Can interrupt on specific tool calls (e.g., `interrupt_on=["send_email_tool"]`).
    *   **Actions:**
        *   **Approve:** Resume workflow as intended.
        *   **Reject:** Stop or change path.
        *   **Edit:** Modify the tool arguments before execution.
    *   Requires `Command` from `langgraph.types` to resume/update state.

***

### Part 2: Code (Jupyter Notebook)

The following JSON content represents the `.ipynb` file containing all the code derived from the video.

**Instructions:**
1.  Copy the code block below.
2.  Save it as a file named `langchain_v1_course.ipynb`.
3.  Open it in Jupyter Notebook, VS Code, or Google Colab/Anti-Gravity.

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# LangChain V1 Updated Crash Course"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup and Imports"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "from dotenv import load_dotenv\n",
    "\n",
    "# Load environment variables (Create a .env file with your keys)\n",
    "load_dotenv()\n",
    "\n",
    "# Explicitly setting keys for demonstration (Best practice is to use .env file)\n",
    "# os.environ['OPENAI_API_KEY'] = os.getenv(\"OPENAI_API_KEY\")\n",
    "# os.environ['GROQ_API_KEY'] = os.getenv(\"GROQ_API_KEY\")\n",
    "# os.environ['GOOGLE_API_KEY'] = os.getenv(\"GOOGLE_API_KEY\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Basic Agent Creation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain.agents import create_agent\n",
    "from langchain_openai import ChatOpenAI\n",
    "\n",
    "# Define a dummy tool function\n",
    "def get_weather(city: str) -> str:\n",
    "    \"\"\"Get the weather for a city.\"\"\"\n",
    "    return f\"The weather in {city} is sunny.\"\n",
    "\n",
    "# Initialize Model\n",
    "model = ChatOpenAI(model=\"gpt-4o\", temperature=0)\n",
    "\n",
    "# Create Agent (Basic implementation)\n",
    "# Note: In the video, create_agent is used as a high-level wrapper. \n",
    "# Depending on the exact version, you might typically use create_react_agent or similar constructors.\n",
    "agent = create_agent(\n",
    "    model=model,\n",
    "    tools=[get_weather],\n",
    ")\n",
    "\n",
    "# Invoking the agent\n",
    "messages = [\n",
    "    {\"role\": \"user\", \"content\": \"What is the weather like in New York?\"}\n",
    "]\n",
    "\n",
    "response = agent.invoke(messages)\n",
    "print(response)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Model Integration (OpenAI, Google, Groq)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain.chat_models import init_chat_model\n",
    "from langchain_openai import ChatOpenAI\n",
    "from langchain_google_genai import ChatGoogleGenerativeAI\n",
    "from langchain_groq import ChatGroq\n",
    "\n",
    "# 1. Using init_chat_model (Unified Interface)\n",
    "# OpenAI\n",
    "model_openai = init_chat_model(\"gpt-4o\", model_provider=\"openai\")\n",
    "print(\"OpenAI Response:\", model_openai.invoke(\"Hello, how are you?\").content)\n",
    "\n",
    "# Google Gemini\n",
    "# Ensure langhcain-google-genai is installed\n",
    "try:\n",
    "    model_google = init_chat_model(\"gemini-2.0-flash\", model_provider=\"google_genai\")\n",
    "    print(\"Google Response:\", model_google.invoke(\"Why do parrots talk?\").content)\n",
    "except Exception as e:\n",
    "    print(f\"Google Error: {e}\")\n",
    "\n",
    "# Groq\n",
    "try:\n",
    "    model_groq = init_chat_model(\"llama3-8b-8192\", model_provider=\"groq\")\n",
    "    print(\"Groq Response:\", model_groq.invoke(\"Explain Quantum Computing briefly.\").content)\n",
    "except Exception as e:\n",
    "    print(f\"Groq Error: {e}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Streaming and Batching"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "model = ChatOpenAI(model=\"gpt-4o\")\n",
    "\n",
    "print(\"--- STREAMING ---\")\n",
    "# Streaming\n",
    "for chunk in model.stream(\"Write a 50 word poem about AI.\"):\n",
    "    print(chunk.content, end=\"\", flush=True)\n",
    "print(\"\\n\\n--- BATCHING ---\")\n",
    "\n",
    "# Batching\n",
    "inputs = [\n",
    "    \"Why do parrots have colorful feathers?\",\n",
    "    \"How do airplanes fly?\",\n",
    "    \"What is Quantum computing?\"\n",
    "]\n",
    "# max_concurrency sets parallel limits\n",
    "batch_responses = model.batch(inputs, config={\"max_concurrency\": 5})\n",
    "\n",
    "for res in batch_responses:\n",
    "    print(f\"Response: {res.content[:50]}...\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Tools & Binding"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain.tools import tool\n",
    "\n",
    "# Define tool using decorator\n",
    "@tool\n",
    "def get_weather(location: str) -> str:\n",
    "    \"\"\"Get the weather at a specific location.\"\"\"\n",
    "    return f\"It is sunny in {location}.\"\n",
    "\n",
    "# Bind tool to model\n",
    "model_with_tools = model.bind_tools([get_weather])\n",
    "\n",
    "# Invoke model with a query requiring the tool\n",
    "response = model_with_tools.invoke(\"What is the weather like in Boston?\")\n",
    "\n",
    "print(\"Tool Calls Generated:\", response.tool_calls)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Messages (System, Human, AI)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain_core.messages import SystemMessage, HumanMessage, AIMessage\n",
    "\n",
    "messages = [\n",
    "    SystemMessage(content=\"You are a helpful coding assistant. Be concise.\"),\n",
    "    HumanMessage(content=\"How do I create a REST API in Python?\")\n",
    "]\n",
    "\n",
    "response = model.invoke(messages)\n",
    "print(response.content)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Structured Output"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from pydantic import BaseModel, Field\n",
    "from typing import List, Optional\n",
    "\n",
    "# 1. Using Pydantic (With Validation)\n",
    "class Movie(BaseModel):\n",
    "    title: str = Field(description=\"The title of the movie\")\n",
    "    year: int = Field(description=\"The release year\")\n",
    "    director: str = Field(description=\"Name of the director\")\n",
    "    rating: float = Field(description=\"Rating out of 10\")\n",
    "\n",
    "model_structured = model.with_structured_output(Movie)\n",
    "response = model_structured.invoke(\"Provide details about the movie Inception.\")\n",
    "print(\"Pydantic Output:\", response)\n",
    "\n",
    "# 2. Using TypedDict (No Runtime Validation)\n",
    "from typing_extensions import TypedDict\n",
    "\n",
    "class MovieDict(TypedDict):\n",
    "    title: str\n",
    "    year: int\n",
    "    director: str\n",
    "\n",
    "model_typeddict = model.with_structured_output(MovieDict)\n",
    "response_td = model_typeddict.invoke(\"Provide details about The Avengers.\")\n",
    "print(\"TypedDict Output:\", response_td)\n",
    "\n",
    "# 3. Nested Structures\n",
    "class Actor(BaseModel):\n",
    "    name: str\n",
    "    role: str\n",
    "\n",
    "class MovieDetails(BaseModel):\n",
    "    title: str\n",
    "    cast: List[Actor]\n",
    "\n",
    "model_nested = model.with_structured_output(MovieDetails)\n",
    "response_nested = model_nested.invoke(\"Who acted in Inception?\")\n",
    "print(\"Nested Output:\", response_nested)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Middleware: Summarization"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain.agents.middleware import SummarizationMiddleware\n",
    "from langchain.checkpoint.memory import MemorySaver # Or InModelSaver depending on version\n",
    "# Note: Imports might vary slightly based on exact langchain/langgraph version installed via UV\n",
    "\n",
    "# Dummy setup simulating the video's agent structure\n",
    "try:\n",
    "    checkpointer = MemorySaver()\n",
    "    \n",
    "    # Middleware configuration (Trigger on 10 messages)\n",
    "    # Note: This syntax assumes the specific agent structure shown in the video\n",
    "    agent_with_summary = create_agent(\n",
    "        model=model,\n",
    "        tools=[],\n",
    "        checkpointer=checkpointer,\n",
    "        middleware=[SummarizationMiddleware(model=model, trigger={\"messages\": 10})]\n",
    "    )\n",
    "    \n",
    "    # Middleware configuration (Trigger on Token count > 550)\n",
    "    agent_token_summary = create_agent(\n",
    "        model=model,\n",
    "        tools=[],\n",
    "        checkpointer=checkpointer,\n",
    "        middleware=[SummarizationMiddleware(model=model, trigger={\"tokens\": 550})]\n",
    "    )\n",
    "    print(\"Agents with summarization middleware created.\")\n",
    "except Exception as e:\n",
    "    print(\"Middleware setup requires specific library versions shown in video.\", e)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Middleware: Human in the Loop (Approval)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from langchain.agents.middleware import HumanInTheLoopMiddleware\n",
    "from langgraph.types import Command # Required for responding to interrupts\n",
    "\n",
    "# Define Tools\n",
    "@tool\n",
    "def send_email_tool(recipient: str, subject: str, body: str):\n",
    "    \"\"\"Sends an email.\"\"\"\n",
    "    return f\"Email sent to {recipient} with subject: {subject}\"\n",
    "\n",
    "@tool\n",
    "def read_email_tool(email_id: str):\n",
    "    \"\"\"Reads an email.\"\"\"\n",
    "    return \"Email content...\"\n",
    "\n",
    "# Setup Agent with Interrupt\n",
    "try:\n",
    "    checkpointer = MemorySaver()\n",
    "    \n",
    "    agent_human = create_agent(\n",
    "        model=model,\n",
    "        tools=[send_email_tool, read_email_tool],\n",
    "        checkpointer=checkpointer,\n",
    "        middleware=[\n",
    "            HumanInTheLoopMiddleware(\n",
    "                interrupt_on=[\"send_email_tool\"], \n",
    "                user_decision=[\"approve\", \"edit\", \"reject\"]\n",
    "            )\n",
    "        ]\n",
    "    )\n",
    "    \n",
    "    # Invocation Config\n",
    "    config = {\"configurable\": {\"thread_id\": \"test_user_1\"}}\n",
    "    \n",
    "    # 1. Trigger the interrupt\n",
    "    print(\"--- Step 1: Requesting Action ---\")\n",
    "    result = agent_human.invoke(\n",
    "        [HumanMessage(content=\"Send an email to john@test.com saying Hello\")], \n",
    "        config=config\n",
    "    )\n",
    "    \n",
    "    # Check for interrupt\n",
    "    # Note: The video shows logic to check if 'interrupt' is in result\n",
    "    # Then uses Command to resume\n",
    "    \n",
    "    # 2. Resuming with Approval\n",
    "    print(\"\\n--- Step 2: Human Approval ---\")\n",
    "    # result = agent_human.invoke(\n",
    "    #     Command(resume={\"decision_type\": \"approve\"}),\n",
    "    #     config=config\n",
    "    # )\n",
    "    # print(result)\n",
    "\n",
    "except Exception as e:\n",
    "    print(\"Human in the loop execution setup:\", e)\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}
```