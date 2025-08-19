#!/usr/bin/env python

from __future__ import annotations
import argparse
import re
import shutil
import subprocess
import textwrap
import os
import random
import string
from pathlib import Path
from contextlib import contextmanager
import time

from .backend import Backend, GroqBackend, OpenaiBackend, GeminiBackend

CODE_BLOCK_REGEX = re.compile(
    r"^```(cpp|c\+\+)?\s*$((.*\n)*)^```\s*$", flags=re.I | re.M
)


class TimeoutException(Exception):
    pass


@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    import signal

    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def clean_code(code: str) -> str:
    """Clean the code by removing unwanted markdown markers or other invalid syntax."""

    # If contains <think> tag, extract only the implementation
    if "<think>" in code:
        # Extract all content after </think> tag
        code_parts = code.split("</think>")[-1].strip()

        # Find the first C++ code block after </think>
        if (code_block_match := CODE_BLOCK_REGEX.search(code_parts)) is not None:
            return code_block_match.group(2).strip()

        # If no code block found, return the raw content after </think>
        return code_parts

    # For regular code blocks without thinking process
    if (code_block_match := CODE_BLOCK_REGEX.search(code)) is not None:
        return code_block_match.group(2).strip()

    return code.strip()


def programmer_agent(backend: Backend, user_query: str) -> str:
    system_message = {
        "role": "system",
        "content": """You are a C++ programmer.
Goal: Write elegant, readable, extensible, efficient code.

Requirements:
1. Keep ALL original content exactly as provided, including:
   - Original comment blocks with problem description
   - Original include statements
   - Original function signatures
   - Original examples in comments
2. Only implement the function body
3. Use modern C++ features and best practices
4. Output the COMPLETE file exactly as provided, with your implementation added
5. Do not add any additional includes or using statements
6. Do not add main() function

Output Format Example:
/*
[Original comment block stays exactly as is]
*/
[Original includes stay exactly as is]
[Original using statements stay exactly as is]
[Original function signature stays exactly as is]
{
    [Your implementation here]
}""",
    }
    user_message = {"role": "user", "content": user_query}
    messages = [system_message, user_message]
    code = backend.chat_completion(messages)
    return clean_code(code)


def compile_and_check(code_file: Path, timeout: int = 10) -> tuple[bool, str]:
    """Compile C++ code and return whether compilation succeeded and any error messages."""
    try:
        output_file = code_file.parent / "test_executable"
        compilation_result = subprocess.run(
            [
                "g++",
                "-std=c++11",
                str(code_file),
                "-I",
                str(code_file.parent),
                "-DCATCH_CONFIG_MAIN",
                "-o",
                str(output_file),
            ],
            timeout=timeout,
            capture_output=True,
            text=True,
        )
        if compilation_result.returncode != 0:
            return False, compilation_result.stderr or compilation_result.stdout
        return True, ""

    except subprocess.TimeoutExpired:
        return False, "Compilation timed out"


def test_designer_agent(backend: Backend, code_file: Path, user_query: str) -> str:
    # create catch.hpp in the same directory as the code file
    catch_header = code_file.parent / "catch.hpp"
    if not catch_header.exists():
        import urllib.request

        urllib.request.urlretrieve(
            "https://github.com/catchorg/Catch2/releases/download/v2.13.7/catch.hpp",
            catch_header,
        )
    """Generate C++ test code for the given implementation."""
    with open(code_file) as f:
        implementation_code = f.read()

    system_message_v1 = {
        "role": "system",
        "content": "You are a test designer. Write C++ unit tests using Catch2 framework. "
        "Use '#include \"catch.hpp\"' and '#include \"generated_code.cpp\"'."
        "Write test cases using TEST_CASE and REQUIRE macros. "
        "Focus on comprehensive test coverage.",
    }

    system_message = {
        "role": "system",
        "content": """You are a C++ test designer.

Goal: Generate comprehensive test cases that verify both functionality and edge cases.

Rules:
1. Structure Requirements:
   - Include required headers only
   - #include "catch.hpp"
   - #include "generated_code.cpp"

2. Test Case Design:
   - Extract function signature and parameters from the implementation
   - Create tests for normal input/output scenarios
   - Add edge cases (empty, minimal, maximal inputs)
   - Test boundary conditions
   - Consider type-specific cases (for numbers, strings, vectors, etc.)

3. Test Organization:
   - Group related test cases logically
   - Each TEST_CASE focuses on one aspect
   - Use descriptive names that indicate what is being tested

4. Assertion Guidelines:
   - Use CHECK for testing expected behavior
   - Test both valid and invalid inputs
   - Verify return values and side effects
   - Compare complex objects correctly (vectors, strings, etc.)

5. Best Practices:
   - Initialize all variables before use
   - Use const when appropriate
   - Follow C++ naming conventions
   - Add clear comments for complex test logic

Output Format:
#include "catch.hpp"
#include "generated_code.cpp"

TEST_CASE("Category - Specific aspect being tested") {
    // Setup test data
    [input type] input = [value];
    [output type] expected = [value];
    
    // Execute and verify
    [output type] result = [function_name](input);
    CHECK(result == expected);
}
""",
    }
    user_message = {
        "role": "user",
        "content": textwrap.dedent(
            f"""\
            Problem:
                {user_query}

            Implementation to test:
            ```cpp
            {implementation_code}
            ```
            
            Write comprehensive unit tests for this implementation.
        """
        ),
    }
    messages = [system_message, user_message]
    test_code = backend.chat_completion(messages)
    return clean_code(test_code)


def run_tests(code_file: Path, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    parent_dir = code_file.parent

    try:
        # write test code to a file
        test_file = parent_dir / "test.cpp"
        with open(test_file, "w") as f:
            f.write(test_code)

        # compile test file
        compile_success, compile_error = compile_and_check(test_file, timeout)
        if not compile_success:
            return False, compile_error

        # execute test and display results
        try:
            with time_limit(timeout):
                result = subprocess.run(
                    ["./test_executable"],
                    cwd=parent_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )

                # Print test results directly
                if result.returncode == 0:
                    print("\nTest Results:")
                    print("=" * 50)
                    print(result.stdout)  # This will show the Catch2 test output
                else:
                    print("\nTest Failures:")
                    print("=" * 50)
                    print(result.stderr)

                return (
                    result.returncode == 0,
                    result.stdout if result.returncode == 0 else result.stderr,
                )

        except TimeoutException:
            return False, "Test execution timed out"

    finally:
        pass


def run_tests_and_correct(
    backend: Backend,
    code_file: Path,
    test_code: str,
    user_query: str,
    max_retries: int,
    interactive: bool,
) -> None:
    """Run the tests and correct the code if needed."""
    tries = 0
    while tries <= max_retries:
        with open(code_file) as f:
            code = f.read()

        if interactive:
            print("Current code:\n")
            print(code)
            input("Press enter to run tests ")

        success, test_result = run_tests(code_file, test_code)
        if success:
            print(f"All tests passed after {tries} retries!")
            print("Final code:\n")
            print(code)
            return

        print(f"Tests failed (attempt {tries + 1}/{max_retries + 1}):")
        print(textwrap.indent(test_result, "    "))

        if tries == max_retries:
            print("Maximum retries reached")
            break

        if interactive:
            print("Updating code...")
            input("Press enter to continue ")

        # Get updated code from programmer agent
        updated_code = programmer_agent(
            backend,
            textwrap.dedent(
                f"""\
                Problem:
                    {user_query}

                Current implementation:
                ```cpp
                {code}
                ```

                Test failures:
                {message}

                Please update the code to pass the tests.
            """
            ),
        )

        # Write updated code
        with open(code_file, "w") as f:
            f.write(updated_code)

        tries += 1


def run(
    backend: Backend, max_retries: int, interactive: bool, specification: str = None
) -> None:
    """
    Run the code generation and testing pipeline
    Args:
        backend: The AI backend to use
        max_retries: Maximum number of retry attempts
        interactive: Whether to run in interactive mode
        specification: Problem specification from dataset (optional)
    """
    if specification:
        user_query = specification
    else:
        user_query = input("Enter your query: ")

    # Generate initial C++ code
    code: str = programmer_agent(backend, user_query)

    # Setup output directory and test directory
    target_dir = Path("target") / "coder_agent"
    test_dir = target_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    # Download catch.hpp if not exists
    catch_header = test_dir / "catch.hpp"
    if not catch_header.exists():
        import urllib.request

        urllib.request.urlretrieve(
            "https://github.com/catchorg/Catch2/releases/download/v2.13.7/catch.hpp",
            catch_header,
        )

    # Write implementation code
    code_file = test_dir / "generated_code.cpp"
    with open(code_file, "w") as f:
        f.write(code)

    # Generate and run tests
    test_code: str = test_designer_agent(backend, code_file, user_query)

    # Write test code
    test_file = test_dir / "test.cpp"
    with open(test_file, "w") as f:
        f.write(test_code)

    run_tests_and_correct(
        backend, code_file, test_code, user_query, max_retries, interactive
    )


def main() -> None:
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "-b",
        "--backend",
        choices=["groq", "openai", "gemini"],
        default="gemini",
        help="Which backend to use.",
    )
    argparser.add_argument(
        "-n",
        "--retries",
        type=int,
        default=4,
        help="Maximum number of iterations in the test-rewrite loop.",
    )
    argparser.add_argument(
        "--no-interactive",
        "--ni",
        action="store_true",
        help="Disable interactive mode.",
    )
    argparser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.0,
        help="The temperature for the model. Should be in the range [0, 1].",
    )
    argparser.add_argument(
        "-m", "--model", help="Name of the specific model for the backend."
    )
    argparser.add_argument(
        "--max-tokens", type=int, default=1500, help="Maximum number of tokens."
    )

    ##V2
    # 新增 dataset 相關參數
    argparser.add_argument(
        "--use-dataset",
        action="store_true",
        help="Use HumanEval dataset instead of interactive input",
    )
    argparser.add_argument(
        "--problem-index",
        type=int,
        default=None,
        help="Specific problem index from dataset to solve",
    )

    ##LLM API
    args = argparser.parse_args()

    if args.backend == "groq":
        backend = GroqBackend()
    elif args.backend == "openai":
        backend = OpenaiBackend()
    elif args.backend == "gemini":
        backend = GeminiBackend()
    else:
        exit(f"Bad backend: {args.backend}")

    backend.max_tokens = args.max_tokens
    backend.temperature = args.temperature
    if args.model is not None:
        backend.model = args.model

    if args.use_dataset:
        from datasets import load_dataset

        ds = load_dataset("bigcode/humanevalpack", "cpp", trust_remote_code=True)[
            "test"
        ]
        print("hi")
        total_problems = len(ds)

        if args.problem_index is not None:
            # 執行單一問題
            specification = ds["prompt"][args.problem_index]
            run(
                backend,
                args.retries,
                interactive=not args.no_interactive,
                specification=specification,
            )
        else:
            # 執行所有問題
            for n in range(total_problems):
                print(f"\nProcessing problem {n}/{total_problems}")
                specification = ds["prompt"][n]
                run(
                    backend,
                    args.retries,
                    interactive=not args.no_interactive,
                    specification=specification,
                )
    else:
        # 原有的互動模式
        run(backend, args.retries, interactive=not args.no_interactive)


if __name__ == "__main__":
    main()
