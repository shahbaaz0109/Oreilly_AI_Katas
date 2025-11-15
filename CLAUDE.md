# CLAUDE.md - Shopwise AI Assistant

## Project Overview

This is an **O'Reilly AI Katas** project: a Streamlit-based conversational AI assistant designed to analyze product and order data through natural language queries. The application uses LangChain's pandas dataframe agent powered by OpenAI's GPT-4 to provide interactive data analysis capabilities.

**Primary Use Case:** Users upload CSV files (products and orders) and ask questions in natural language to gain insights from their data.

## Codebase Structure

```
/home/user/Oreilly_AI_Katas/
├── Oreilly_AI_Assistant.py           # Main application (190 lines)
├── README.txt                         # Setup and usage documentation
├── Team ValueAdd - AI Powered Product Assistant Document.pdf
└── CLAUDE.md                          # This file
```

**Note:** This is a single-file application with a simple, flat directory structure.

## Key Files

### `Oreilly_AI_Assistant.py` (Main Entry Point)

**Purpose:** Streamlit web application providing the AI chat interface

**Key Components:**
- **API Key Validation (lines 1-50):** Validates OpenAI API keys using GPT-4o
- **Session State Initialization (lines 51-80):** Manages chat history and memory
- **Sidebar UI (lines 81-120):** API key input, file uploads, chat reset
- **Agent Creation (lines 121-150):** Creates pandas dataframe agent when CSVs are loaded
- **Chat Interface (lines 151-190):** Message display and query handling

**Important Implementation Details:**
- Uses `create_pandas_dataframe_agent` with `allow_dangerous_code=True` (executes Python dynamically)
- Temperature set to 0 for deterministic analysis
- Max iterations limited to 10 per query
- Combines both product and order dataframes for complete dataset analysis
- Implements conversation memory via LangChain's `ConversationBufferMemory`

## Dependencies

Install with:
```bash
pip install langchain openai pandas streamlit python-dotenv langchain-experimental langchain-openai langchain-core langchain_community
```

**Key Dependencies:**
- `streamlit` - Web UI framework
- `langchain-experimental` - Pandas dataframe agent
- `langchain-openai` - GPT-4 integration
- `pandas` - Data manipulation
- `python-dotenv` - Environment variable management

## How to Run

```bash
# Start the Streamlit application
streamlit run Oreilly_AI_Assistant.py
```

**Access:** The app will open at `http://localhost:8501`

## Usage Workflow

1. Enter your OpenAI API key in the sidebar (validated automatically)
2. Upload Product CSV and Order CSV files
3. Ask questions about the data (e.g., "What are the top 5 products by revenue?")
4. View AI-generated insights and analysis
5. Clear chat history using the sidebar button if needed

## Common Tasks

### Adding New Features

**To modify the agent configuration:**
- Edit the `create_pandas_dataframe_agent()` call around line 130
- Key parameters: `temperature`, `max_iterations`, `verbose`, `agent_type`

**To add new data sources:**
- Add file uploader in sidebar (around line 100)
- Include new dataframe in the agent creation (around line 135)

**To customize the UI:**
- Modify Streamlit components (titles, descriptions, layouts)
- Add custom CSS using `st.markdown()` with unsafe_allow_html=True

### Debugging

**Enable verbose mode:**
```python
agent = create_pandas_dataframe_agent(
    ...,
    verbose=True,  # Shows agent reasoning steps
    ...
)
```

**Check session state:**
```python
st.write(st.session_state)  # Display all session variables
```

## Important Notes

### Security Considerations

- **`allow_dangerous_code=True`:** The agent executes arbitrary Python code to analyze data. This is necessary for pandas operations but poses security risks if untrusted data is processed.
- **API Key Storage:** Keys are stored in session state and written to `.env` files. Consider using Streamlit secrets for production deployments.

### Data Requirements

- **CSV Format:** Application expects two CSV files (products and orders)
- **No Sample Data:** Repository doesn't include example CSV files
- **Complete Display:** Pandas is configured to show complete data without truncation (`pd.set_option('display.max_colwidth', None)`)

### AI Model Configuration

- **Primary Model:** GPT-4 (for data analysis)
- **Validation Model:** GPT-4o (for API key validation)
- **Temperature:** 0 (deterministic responses)
- **Agent Type:** OpenAI Functions agent

### Limitations

- No automated tests or test coverage
- No CI/CD configuration
- Single-file architecture (may need refactoring for scalability)
- No error handling for malformed CSV files
- Chat history persists only during session (not saved to database)

## Development Guidelines

### Making Changes

1. Always test with sample CSV files before committing
2. Verify API key validation still works after modifications
3. Test the agent's ability to answer common data analysis questions
4. Check that conversation memory is maintained across queries

### Code Style

- The codebase uses a linear, procedural style
- Streamlit components are organized top-to-bottom matching UI layout
- Session state keys: `api_key_valid`, `messages`, `memory`, `combined_df`

### Testing Locally

```bash
# Test with your own OpenAI API key
export OPENAI_API_KEY="your-key-here"
streamlit run Oreilly_AI_Assistant.py
```

## Git Workflow

**Current Branch:** `claude/write-clau-documentation-01B9vwXQWKB1SgQTWV8BANDC`

**Commit Guidelines:**
- Use descriptive commit messages
- Test functionality before committing
- Push to the designated Claude branch

```bash
git add .
git commit -m "Description of changes"
git push -u origin claude/write-clau-documentation-01B9vwXQWKB1SgQTWV8BANDC
```

## Troubleshooting

**"API key validation failed"**
- Verify the API key is correct
- Check OpenAI API quota and billing status
- Ensure internet connectivity

**"Agent failed to respond"**
- Check CSV file format and structure
- Verify data isn't too large (pandas limitations)
- Review max_iterations setting (may need more iterations)

**"Module not found" errors**
- Run the pip install command from Dependencies section
- Verify Python version compatibility (Python 3.8+ recommended)

## Additional Resources

- **README.txt** - Detailed setup and usage instructions
- **Project Documentation** - See PDF file for project context
- **LangChain Docs** - https://python.langchain.com/docs/
- **Streamlit Docs** - https://docs.streamlit.io/

## Project Context

This is part of the O'Reilly AI Katas initiative, focusing on practical AI application development. The project demonstrates:
- Integration of LLMs with data analysis tools
- Building user-friendly AI interfaces with Streamlit
- Implementing conversational AI with memory
- Practical application of LangChain agents

---

**Last Updated:** 2025-11-15
**Maintainer:** shahbaaz0109
**License:** Not specified in repository
