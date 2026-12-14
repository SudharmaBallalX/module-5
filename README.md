# Smart Trip & Schedule Planner

A chat-based Streamlit app for creating and refining trip itineraries, study schedules, and INR (₹) budgets. A LangGraph workflow routes requests between a planner agent and a budget agent, coordinated by a supervisor.

## Features

- Create or revise trips, study plans, and schedules through chat.
- Estimate and update itemized budgets in Indian rupees.
- Keep the current plan and budget available during follow-up messages.
- Use quick-start prompts and inspect the agent handoffs for the latest turn.

## Requirements

- Python 3.10 or later
- A Google Gemini API key

## Setup

1. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Create a `.env` file in the project directory and add your API key:

   ```env
   GOOGLE_API_KEY=your_google_api_key
   ```

   Keep this key private. Do not commit `.env` to source control.

## Run

From the project directory, start the app with:

```powershell
streamlit run app.py
```

Streamlit will print a local URL to open in your browser.

## Project files

- `app.py` — Streamlit interface and chat state.
- `graph_app.py` — Gemini setup, specialist agents, tools, and LangGraph workflow.
- `requirements.txt` — Python dependencies.

The default Gemini model is set by `DEFAULT_MODEL` in `graph_app.py`.