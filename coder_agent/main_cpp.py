#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import string
import subprocess
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from datetime import datetime, timedelta

from datasets import load_dataset

from .backend import Backend, GeminiBackend, GroqBackend, OpenaiBackend

CODE_BLOCK_REGEX = re.compile(
    r"^```(cpp|c\+\+)?\s*$((.*\n)*)^```\s*$", flags=re.I | re.M
)

type Result = tuple[
    Literal["success", "compilation-failed", "execution-failed", "timeout-failure"], str
]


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


def load_prompt_template(filename):
    """Load a prompt template from a file."""
    prompt_dir = Path("prompt")  # 存放 prompt 的目錄
    prompt_file = prompt_dir / filename

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    with open(prompt_file, "r", encoding="utf-8") as f:
        return f.read()


def programmer_agent(backend: Backend, user_query: str) -> str:
    # 讀取系統提示
    system_prompt = load_prompt_template("programmer_prompt.txt")
    # print(system_prompt)

    system_message = {
        "role": "system",
        "content": textwrap.dedent(system_prompt),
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
            return (
                False,
                compilation_result.stderr.strip() or compilation_result.stdout.strip(),
            )
        return True, ""

    except subprocess.TimeoutExpired:
        return False, "Compilation timed out"


def test_designer_agent(
    backend: Backend, code_file: Path, user_query: str, include_code_in_tests: bool
) -> str:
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

    # 讀取系統提示
    system_prompt = load_prompt_template("test_designer_prompt.txt")
    # print(system_prompt)

    system_message = {
        "role": "system",
        "content": textwrap.dedent(system_prompt),
    }
    # print(system_message)

    user_message = {
        "role": "user",
        "content": textwrap.dedent(
            f"""
        Problem:
            {user_query}

        {
            '''Code to be tested 
        ```cpp
        '''
            + implementation_code
            + '''
        ```'''
            if include_code_in_tests
            else ""
        }
         
    """
        ),
    }
    # print(user_message)

    messages = [system_message, user_message]
    test_code = backend.chat_completion(messages)
    return clean_code(test_code)


def run_tests(code_file: Path, test_file: Path, timeout: int = 10) -> Result:
    parent_dir = code_file.parent

    try:
        # compile test file
        compile_success, compile_error = compile_and_check(test_file, timeout)
        if not compile_success:
            return "compilation-failed", compile_error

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
                # if result.returncode == 0:
                #     print("\nTest Results:")
                #     print("=" * 50)
                #     print(result.stdout)  # This will show the Catch2 test output
                # else:
                #     print("\nTest Failures:")
                #     print("=" * 50)
                #     print(result.stderr)

                if result.returncode == 0:
                    return ("success", result.stdout)
                else:
                    return ("execution-failed", result.stdout)

        except TimeoutException:
            return "timeout-failure", "Test execution timed out"

    finally:
        pass


def run_tests_and_correct(
    backend: Backend,
    target_dir: Path,
    code_file: Path,
    test_file: Path,
    user_query: str,
    max_retries: int,
    interactive: bool,
) -> tuple[Result, list[dict]]:  # 修改返回類型為元組
    """Run the tests and correct the code if needed."""
    tries = 0
    all_iterations = []  # 存儲所有迭代結果

    while True:
        with open(code_file) as f:
            code = f.read()

        if interactive:
            print("Current code:\n")
            print(code)
            input("Press enter to run tests ")

        temporary_code_file = target_dir / "generated_code.cpp"
        with open(temporary_code_file, "w") as f:
            f.write(code)
        result = run_tests(code_file, test_file)
        temporary_code_file.unlink()

        # 存儲這次迭代的結果
        all_iterations.append(
            {"iteration": tries + 1, "status": result[0], "message": result[1]}
        )

        # Save test result.
        with open(target_dir / f"result_v{1 + tries}.txt", "w") as f:
            print(result[0], file=f)
            print(file=f)
            print(result[1], file=f)

        # print(test_result)
        if result[0] == "success":
            print(f"All tests passed after {tries} retries!")
            print("Final code:\n")
            print(code)
            return result, all_iterations  # 返回最終結果和所有迭代

        print(f"Tests failed (attempt {tries + 1}/{max_retries + 1}):")
        print(textwrap.indent(result[1], "    "))

        if tries == max_retries:
            print("Maximum retries reached")
            return result, all_iterations  # 返回最終結果和所有迭代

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
                {result[0]}: {result[1]}

                Please update the code to pass the tests.
            """
            ),
        )

        # use reasoning model
        # prompt: between the updated_code: reason
        # please think and rewrite the code

        # Write updated code
        code_file = target_dir / f"v{2 + tries}.cpp"
        with open(code_file, "w") as f:
            f.write(updated_code)

        tries += 1


def run(
    name: str,
    backend: Backend,
    max_retries: int,
    interactive: bool,
    include_code_in_tests: bool,
    specification: str = "",
    base_dir: Path = None,
) -> tuple[Result, list[dict]]:  # 修改返回類型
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
    if base_dir is not None:
        target_dir = base_dir / name
    else:
        target_dir = Path("target") / name

    target_dir.mkdir(parents=True, exist_ok=True)

    # Download catch.hpp if not exists
    catch_header = target_dir / "catch.hpp"
    if not catch_header.exists():
        import urllib.request

        urllib.request.urlretrieve(
            "https://github.com/catchorg/Catch2/releases/download/v2.13.7/catch.hpp",
            catch_header,
        )

    # Write implementation code
    code_file = target_dir / "v1.cpp"
    with open(code_file, "w") as f:
        f.write(code)

    # Generate and run tests
    test_code: str = test_designer_agent(
        backend, code_file, user_query, include_code_in_tests
    )

    # Write test code
    test_file = target_dir / "test.cpp"
    with open(test_file, "w") as f:
        f.write(test_code)

    # 直接傳遞迭代結果
    return run_tests_and_correct(
        backend, target_dir, code_file, test_file, user_query, max_retries, interactive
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
        default=2,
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
    argparser.add_argument(
        "-i",
        "--include-code-in-tests",
        action="store_true",
        help="Give the tester agent the code from the coder agent as well.  This is not default.",
    )
    # Move these arguments before parse_args()
    argparser.add_argument(
        "--use-dataset",
        action="store_true",
        help="Use HumanEval dataset instead of interactive input",
    )
    argparser.add_argument(
        "--problem-index",
        type=int,
        default=None,
        help="Specific problem index from dataset to solve (0-based) range: 0-163",
    )
    argparser.add_argument(
        "--start-at", type=int, help="Start at this problem index, range:0-163."
    )
    argparser.add_argument(
        "--end-at",
        type=int,
        help="End at this problem index (inclusively), range:0-163.",
    )

    ##LLM API
    args = argparser.parse_args()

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

    backend_model = "gemini-2.0-flash"
    "gemini-2.0-flash"
    "gemini-2.5-pro-preview-05-06"
    # "gemini-1.5-pro"

    # "gpt-4o-mini"
    ##groq
    # "llama-3.3-70b-versatile"
    # "llama3-70b-8192"
    # if args.model is not None:
    #     backend.model = args.model
    # else:
    #     backend.model = backend_model

    model_folder = "new_prompt_pr_wout_cot/" + args.backend + "_" + backend_model
    target_dir: Path = Path("./target") / model_folder

    try:
        target_dir.rmdir()
    except FileNotFoundError:
        pass
    except OSError:
        answer = input(
            "The target directory is not empty, should I remove it? [Y/n], [C/continue and not remove]: "
        )
        if answer.lower() in ["y", "yes"]:
            shutil.rmtree(target_dir)
        if answer.lower() in ["c", "continue middle"]:
            pass
        else:
            print("Ok, exiting...")
            return
    ####

    # 確保目標目錄存在
    target_dir.mkdir(parents=True, exist_ok=True)

    # 初始化計時相關變數
    timing_file = target_dir / "time.txt"
    total_elapsed_time = timedelta()

    # 讀取之前的計時記錄（如果存在）
    if timing_file.exists():
        try:
            with open(timing_file, "r") as f:
                time_str = f.read().strip()
                if time_str:
                    # 將字符串轉換為秒數
                    parts = time_str.split(":")
                    if len(parts) == 3:  # 格式為 HH:MM:SS
                        hours, minutes, seconds = map(int, parts)
                        total_elapsed_time = timedelta(
                            hours=hours, minutes=minutes, seconds=seconds
                        )
                    print(f"繼續計時，已累計執行時間：{time_str}")
        except Exception as e:
            print(f"讀取時間檔案時出錯：{e}，將重新開始計時")

    # 開始計時
    start_time = datetime.now()
    print(f"開始計時：{start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        if args.use_dataset:
            ds = load_dataset("bigcode/humanevalpack", "cpp", trust_remote_code=True)["test"]  # type: ignore
            print("hi")
            total_problems = len(ds)

            if args.problem_index is not None:
                # 執行單一問題
                problem_start_time = datetime.now()
                print(
                    f"開始處理問題 {args.problem_index}，時間：{problem_start_time.strftime('%H:%M:%S')}"
                )

                specification = ds["prompt"][args.problem_index]  # type: ignore
                final_result, iterations = run(
                    f"problem-{args.problem_index}",
                    backend,
                    args.retries,
                    interactive=not args.no_interactive,
                    include_code_in_tests=args.include_code_in_tests,
                    specification=specification,
                    base_dir=target_dir,
                )

                problem_end_time = datetime.now()
                problem_elapsed = problem_end_time - problem_start_time
                print(
                    f"問題 {args.problem_index} 處理完成，耗時：{str(problem_elapsed).split('.')[0]}"
                )

                # 為單一問題創建 results.json
                results_file = target_dir / "results.json"

                # 檢查文件是否已存在，如果存在則讀取現有結果
                existing_results = {}
                if results_file.exists():
                    try:
                        with open(results_file, "r") as f:
                            existing_results = json.load(f)
                    except json.JSONDecodeError:
                        existing_results = {}

                # 格式化迭代結果
                formatted_iterations = []
                for iteration_index, iteration in enumerate(iterations):
                    formatted_iterations.append(
                        {
                            "iteration": iteration_index + 1,
                            "status": iteration.get("status"),
                            "message": iteration.get("message"),
                        }
                    )

                # 更新結果，包含迭代信息與時間
                existing_results[str(args.problem_index)] = {
                    "problem_id": args.problem_index,
                    "final_status": final_result[0],
                    "final_message": final_result[1],
                    "iterations": formatted_iterations,
                    "total_iterations": len(iterations),
                    "execution_time": str(problem_elapsed).split(".")[
                        0
                    ],  # 記錄執行時間，去掉微秒部分
                }

                # 寫回文件
                with open(results_file, "w") as f:
                    json.dump(existing_results, f, indent=2)
                print(f"The results are printed to {results_file}")

            else:
                # 執行多個問題
                # 確保 target_dir 存在
                target_dir.mkdir(parents=True, exist_ok=True)
                results_file = target_dir / "results.json"

                # 檢查文件是否已存在，如果存在則讀取現有結果
                existing_results = {}
                if results_file.exists():
                    try:
                        with open(results_file, "r") as f:
                            existing_results = json.load(f)
                    except json.JSONDecodeError:
                        existing_results = {}

                start_idx: int = args.start_at if args.start_at is not None else 0
                end_idx: int = (
                    args.end_at if args.end_at is not None else total_problems - 1
                )

                for n in range(
                    start_idx, end_idx + 1
                ):  # Added +1 to make end_idx inclusive
                    print(
                        f"\nProcessing problem {n} #progress:({n + 1}/{end_idx - start_idx + 1})"
                    )

                    # 檢查這個問題是否已經在結果中
                    if str(n) in existing_results:
                        print(f"Problem {n} already processed, skipping...")
                        continue

                    # 為每個問題記錄執行時間
                    problem_start_time = datetime.now()
                    print(
                        f"開始處理問題 {n}，時間：{problem_start_time.strftime('%H:%M:%S')}"
                    )

                    specification = ds["prompt"][n]  # type: ignore
                    final_result, iterations = run(
                        f"problem-{n}",
                        backend,
                        args.retries,
                        interactive=not args.no_interactive,
                        include_code_in_tests=args.include_code_in_tests,
                        specification=specification,
                        base_dir=target_dir,
                    )

                    problem_end_time = datetime.now()
                    problem_elapsed = problem_end_time - problem_start_time
                    print(
                        f"問題 {n} 處理完成，耗時：{str(problem_elapsed).split('.')[0]}"
                    )

                    # 格式化迭代結果
                    formatted_iterations = []
                    for iteration_index, item_dict in enumerate(iterations):
                        status = item_dict["status"]
                        message = item_dict["message"]
                        formatted_iterations.append(
                            {
                                "iteration": iteration_index + 1,
                                "status": status,
                                "message": message,
                            }
                        )

                    # 更新結果字典，使用問題索引作為鍵，並包含迭代信息與時間
                    existing_results[str(n)] = {
                        "problem_id": n,
                        "final_status": final_result[0],
                        "final_message": final_result[1],
                        "iterations": formatted_iterations,
                        "total_iterations": len(iterations),
                        "execution_time": str(problem_elapsed).split(".")[
                            0
                        ],  # 記錄執行時間，去掉微秒部分
                    }

                    # 每處理一個問題就保存一次結果，防止中途崩潰丟失數據
                    with open(results_file, "w") as f:
                        json.dump(existing_results, f, indent=2)
                    print(f"The results are printed to {results_file}")

                    # 更新並保存總執行時間
                    current_elapsed = (datetime.now() - start_time) + total_elapsed_time
                    hours, remainder = divmod(current_elapsed.total_seconds(), 3600)
                    minutes, seconds = divmod(remainder, 60)
                    time_str = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"

                    with open(timing_file, "w") as f:
                        f.write(time_str)
                    print(f"累計執行時間已更新：{time_str}")

        else:
            # 原有的互動模式
            run(
                "custom-prompt",
                backend,
                args.retries,
                interactive=not args.no_interactive,
                include_code_in_tests=args.include_code_in_tests,
            )

    finally:
        # 無論如何都記錄總執行時間
        end_time = datetime.now()
        elapsed_time = end_time - start_time
        total_time = elapsed_time + total_elapsed_time

        # 格式化為 HH:MM:SS
        hours, remainder = divmod(total_time.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        time_str = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"

        with open(timing_file, "w") as f:
            f.write(time_str)

        print(f"\n本次執行時間：{str(elapsed_time).split('.')[0]}")
        print(f"累計總執行時間：{time_str}")
        print(f"時間記錄已保存到：{timing_file}")


if __name__ == "__main__":
    main()
