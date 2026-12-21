import hashlib

from or_verify.eval import multi_instance, prompts
from or_verify.eval.datasets import Problem

# Recorded in every v2 run.json; training refuses samples from another prompt.
V2_SHA256 = "dfb19d3083325f616fa527a3a62c75ac7cd9145d54ef5e33f7e525dc2bbc0165"


def test_v2_is_unchanged_and_still_the_default() -> None:
    assert prompts.VERSION == "v2"
    assert hashlib.sha256(prompts.SYSTEM.encode()).hexdigest() == V2_SHA256
    assert prompts.SYSTEMS["v2"] is prompts.SYSTEM


def test_v3_adds_exactly_the_infeasibility_sentence() -> None:
    v2, v3 = prompts.SYSTEMS["v2"], prompts.SYSTEMS["v3"]
    assert v3.replace("\n\n" + prompts.INFEASIBILITY, "", 1) == v2
    assert v3.endswith("Respond with a single ```python code block and nothing else.")


def test_v2_domain_adds_exactly_the_domain_sentence() -> None:
    v2, v2d = prompts.SYSTEMS["v2"], prompts.SYSTEMS["v2-domain"]
    assert v2d.replace("\n\n" + prompts.DOMAIN, "", 1) == v2
    assert prompts.INFEASIBILITY not in v2d


def test_messages_use_the_requested_version() -> None:
    problem = Problem(id="x/0", question="Maximise x.", answer=1.0)
    assert prompts.messages(problem)[0]["content"] == prompts.SYSTEM
    assert prompts.messages(problem, "v3")[0]["content"] == prompts.SYSTEM_V3
    assert prompts.messages(problem, "v3")[1] == {"role": "user", "content": "Maximise x."}


def test_multi_instance_prompts_differ_by_the_same_sentence() -> None:
    v1, v2 = multi_instance.SYSTEMS["v1"], multi_instance.SYSTEMS["v2"]
    assert multi_instance.PROMPT_VERSION == "v1"
    assert v2.replace("\n\n" + prompts.INFEASIBILITY, "", 1) == v1
