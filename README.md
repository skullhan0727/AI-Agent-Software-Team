# AI Agent Software Team

An experimental project that uses LLMs to automatically generate and test **C++ code**.  
The system builds an **iterative loop** between a *programmer agent* (writes C++ functions) and a *test designer agent* (writes Catch2 tests), correcting code until all tests pass.

---

## Author
- **Name**: Meng-Han (Winny) Chang   

---

## Purpose
The purpose of this project is to explore how **LLM-based multi-agent systems** can support software development. Specifically, the system automates:

1. Generating C++ implementations from problem specifications  
2. Designing and running unit tests  
3. Iteratively fixing code until correctness is achieved  

This work supports Scania’s broader goal of applying AI agents in software engineering.

---

## Procedure

1. **Input**  
   - The user provides a problem specification (either interactively or via the HumanEval dataset).  

2. **Programmer Agent**  
   - Generates C++ functions with modern C++ best practices  
   - Functions avoid side effects (no printing or file I/O)  
   - Includes headers and documentation  

3. **Test Designer Agent**  
   - Generates Catch2 unit tests for the implementation  
   - Tests are compiled and executed automatically  

4. **Iterative Improvement**  
   - If tests fail, error messages are fed back to the programmer agent  
   - The programmer agent rewrites code to fix the issues  
   - Loop continues until success or maximum retries are reached  

5. **Results & Logging**  
   - Iteration results (status, error messages, elapsed time) are saved in `target/<backend>_<model>/results.json`  
   - Execution time is tracked in `time.txt`  




## Environment Setup

### Requirements
- **Python**: 3.10 or higher  
- **Poetry**: for dependency management  
- **g++**: C++ compiler (with C++11 support)  

### API Keys
The project supports multiple backends:
- **Groq**
- **OpenAI**
- **Gemini**

Create a `.env` file in the project root with your API key(s):  

```bash
GROQ_API_KEY=your_groq_api_key

OPENAI_API_KEY=your_openai_api_key

GOOGLE_API_KEY=your_google_gemini_api_key
```

You can copy from the included `.env.example` file.

---

## Installation

```bash
poetry install
```

---

## Running

### Interactive mode

```bash
poetry run python main_cpp.py
```

You will be prompted to enter a problem specification.

### Dataset mode (HumanEvalPack C++)

```bash
poetry run python main_cpp.py --use-dataset --problem-index 0
```

Runs the pipeline on the selected dataset problem.

### CLI Options

* `-b / --backend` → Choose backend: `groq`, `openai`, `gemini` (default: `gemini`)
* `-n / --retries` → Max number of test-rewrite iterations (default: 2)
* `--no-interactive / --ni` → Disable interactive mode
* `-t / --temperature` → Model temperature (0–1, default: 0.0)
* `-m / --model` → Specific model for chosen backend
* `--max-tokens` → Token limit (default: 1500)
* `-i / --include-code-in-tests` → Pass generated code into test generation
* `--use-dataset` → Use HumanEval dataset instead of manual input
* `--problem-index` → Run a specific problem (0–163)
* `--start-at`, `--end-at` → Run a batch of problems

### Example

```bash
poetry run python main_cpp.py -b groq -n 3 --use-dataset --problem-index 5
```

---

## Output

* **Generated code**: `target/<backend>_<model>/problem-<id>/vX.cpp`
* **Generated tests**: `target/<backend>_<model>/problem-<id>/test.cpp`
* **Results log**: `target/<backend>_<model>/results.json`
* **Execution time**: `target/<backend>_<model>/time.txt`

---

## Limitations

* Test cases are **not refined** if they are faulty.
* If tests contain bugs, the system cannot self-correct them.
* Final quality depends on initial test generation.

---

## Dependencies

* [Catch2](https://github.com/catchorg/Catch2) for C++ unit testing
* [datasets](https://huggingface.co/docs/datasets) for HumanEval benchmark
* Python libraries (via Poetry): `openai`, `google-generativeai`, `datasets`, etc.


