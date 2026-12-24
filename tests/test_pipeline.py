"""End-to-end tests on a small generated set with the simulated reader."""
import random

import pytest

from uraikal.backends import CachedBackend, CacheMiss, SimBackend
from uraikal.checks import failing, run_checks
from uraikal.evaluate import judge, load_cases
from uraikal.pipeline import Uraikal, analyse_all_modes
from uraikal.schema import DOC_TYPES, normalise_doc
from uraikal.synth import FAULTS, generate, make_case


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("cases")
    generate(out, 16, seed=11)
    return out


@pytest.mark.parametrize("fault", ["none"] + FAULTS)
def test_every_fault_is_detectable_from_truth(fault):
    rng = random.Random(hash(fault) % 1000)
    for _ in range(5):
        case = make_case(rng, "x", fault, "clean")
        normed = {d: normalise_doc(d, case["docs"][d]) for d in DOC_TYPES}
        fails = failing(run_checks(normed))
        assert bool(fails) == (fault != "none"), (fault, fails)


def test_perfect_reader_is_always_right(data):
    perfect = SimBackend(noise=0, abstain=0, correlated=0)
    for case in load_cases(data):
        res = Uraikal(perfect).analyse(case["images"], "full")
        assert res.verdict == case["expected_verdict"]
        assert judge(res.verdict, res.failing, case) == "correct"


def test_untrusted_fields_never_produce_clear(data):
    # a reader that abstains on everything must never auto-clear
    blind = SimBackend(noise=0, abstain=1.0, correlated=0)
    for case in load_cases(data)[:4]:
        res = Uraikal(blind).analyse(case["images"], "full")
        assert res.verdict == "REVIEW"


def test_full_mode_reduces_silent_errors(data):
    noisy = SimBackend(noise=0.08, abstain=0.02, correlated=0.0, seed=3)
    silent = {"baseline": 0, "full": 0}
    for case in load_cases(data):
        res = analyse_all_modes(noisy, case["images"], ("baseline", "full"))
        for m, r in res.items():
            silent[m] += judge(r.verdict, r.failing, case) in ("missed", "false_alarm", "wrong_reason")
    assert silent["full"] <= silent["baseline"]
    assert silent["full"] == 0  # with independent errors, two-read agreement catches them


def test_cache_replay_is_exact(data, tmp_path):
    cases = load_cases(data)[:3]
    cache = tmp_path / "cache.jsonl"
    live = CachedBackend(SimBackend(noise=0.1, seed=5), cache)
    first = [Uraikal(live).analyse(c["images"], "full").verdict for c in cases]
    replay = CachedBackend(None, cache, model_tag=live.model_tag, replay_only=True)
    again = [Uraikal(replay).analyse(c["images"], "full").verdict for c in cases]
    assert first == again
    with pytest.raises(CacheMiss):
        Uraikal(replay).analyse(load_cases(data)[5]["images"], "full")
