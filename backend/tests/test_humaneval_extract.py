"""Extract code from echo responses, archives, and Markdown variations."""

from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.extract import extract_code

FENCE: str = "`" * 3
CODE: str = "def add(a: int, b: int) -> int:\n    return a + b\n"


def block(code: str, label: str = "python") -> str:
    """Return code in a closed block with a label."""
    return f"{FENCE}{label}\n{code}{FENCE}"


def test_one_python_block_gives_its_code() -> None:
    assert extract_code(block(CODE)) == CODE


def test_the_text_around_the_block_is_left_out() -> None:
    content = f"Here is the function:\n\n{block(CODE)}\n\nIt adds two numbers."
    assert extract_code(content) == CODE


def test_a_block_without_a_label_counts_as_python() -> None:
    assert extract_code(block(CODE, label="")) == CODE


def test_a_block_of_another_language_is_skipped() -> None:
    content = block("pip install nothing\n", label="bash") + "\n" + block(CODE)
    assert extract_code(content) == CODE


def test_bare_code_without_backticks_is_taken_whole() -> None:
    assert extract_code(CODE) == CODE


def test_a_block_that_never_closes_gives_no_code() -> None:
    assert extract_code(f"{FENCE}python\n{CODE}") is None


def test_an_empty_answer_gives_no_code() -> None:
    assert extract_code(None) is None
    assert extract_code("  \n") is None


def test_the_echo_gives_back_the_prompt_and_the_reference_solution() -> None:
    prompt = 'def add(a: int, b: int) -> int:\n    """Add two numbers."""\n'
    solution = "    return a + b\n"
    content = echo_completion(prompt, solution)["choices"][0]["message"]["content"]
    assert extract_code(content) == prompt + solution


def test_a_closing_fence_can_follow_the_last_line_of_code() -> None:
    content = f"{FENCE}python\n{CODE.rstrip()}{FENCE}"
    assert extract_code(content) == CODE.rstrip()


def test_the_entry_point_is_preferred_over_an_earlier_example() -> None:
    example = "print(add(1, 2))\n"
    content = f"Usage first:\n\n{block(example)}\n\nThe function:\n\n{block(CODE)}"
    assert extract_code(content) == example
    assert extract_code(content, entry_point="add") == CODE


def test_bare_code_with_a_syntax_error_is_preserved() -> None:
    code = "def add(:\n    return 0\n"
    assert extract_code(code, entry_point="add") == code
