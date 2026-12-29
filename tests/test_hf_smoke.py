"""Opt-in random-checkpoint regression: forced EOS must not override masks."""

from functools import wraps
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from constrained_generation.hf import require_masked, run


def write_word_checkpoint(path, generation_defaults, dtype=None):
    """Save a random one-layer GPT-2 whose only program token is STOP."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    torch.set_num_threads(1)
    torch.manual_seed(7)
    tokenizer = Tokenizer(models.WordLevel({"<eos>": 0, "<unk>": 1, "STOP": 2, "<bos>": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>", bos_token="<bos>", model_max_length=1024
    )
    fast.save_pretrained(path)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=4,
            n_positions=1024,
            n_ctx=1024,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=3,
            eos_token_id=0,
        )
    ).eval()
    for name, value in generation_defaults.items():
        setattr(model.generation_config, name, value)
    model.to(dtype or torch.float32).save_pretrained(path)
    return fast, model


class MaskAuditTests(unittest.TestCase):
    def test_token_outside_the_mask_is_reported(self):
        masks = {(): [2], (2,): [0]}
        require_masked([2, 0], masks.__getitem__)
        for ids, position in (([0], 0), ([2, 2], 1)):
            with self.subTest(ids=ids), self.assertRaisesRegex(RuntimeError, f"position {position}.*outside the mask"):
                require_masked(ids, masks.__getitem__)


@unittest.skipUnless(os.environ.get("RUN_ML_SMOKE") == "1", "Set RUN_ML_SMOKE=1 with the ml extra installed")
class LocalHuggingFaceSmoke(unittest.TestCase):
    def test_bytelevel_compiled_masks_match_reference_and_run_actual_beams(self):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        from constrained_generation.beam_hf import run_beams
        from constrained_generation.compiled import tokenizer_backend
        from constrained_generation.core import COMMANDS, Grammar, SemanticGrammar, State, token_allowlist

        torch.set_num_threads(1)
        torch.manual_seed(7)
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(
            list(COMMANDS) + ["STOP"],
            trainers.BpeTrainer(
                vocab_size=300, special_tokens=["<eos>", "<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
            ),
        )
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>", model_max_length=1024
        )
        initial = State(items=(("a", 3, 2),))
        for semantic in (False, True):
            backend = tokenizer_backend(fast, len(fast), initial, semantic)
            self.assertEqual(backend.stats()["backend"], "compiled_token_trie")
            grammar = SemanticGrammar(initial) if semantic else Grammar()
            for prefix in ("", "M", "MOVE ", "MOVE E ", "MOVE E 1;", "MOVE E 1;P", "STOP"):
                ids = tuple(fast(prefix, add_special_tokens=False)["input_ids"])
                self.assertEqual(fast.decode(ids), prefix)
                state = backend.compiler.state_for_prefix(prefix)
                self.assertIsNotNone(state)
                self.assertEqual(
                    set(backend.allowed(ids, state)), set(token_allowlist(fast, list(ids), grammar, len(fast)))
                )
            fallback = tokenizer_backend(fast, len(fast), initial, semantic, force_reference=True)
            self.assertEqual(fallback.stats()["backend"], "slow_reference_tokenizer")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            fast.save_pretrained(path)
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=len(fast),
                    n_positions=1024,
                    n_ctx=1024,
                    n_embd=8,
                    n_layer=1,
                    n_head=2,
                    eos_token_id=fast.eos_token_id,
                )
            )
            model.save_pretrained(path)
            report = run_beams(str(path), count=1, token_budget=4, beam_width=2)
            self.assertTrue(report["learned_model_evaluated"])
            self.assertFalse(report["kv_cache"])
            for mode in report["approaches"].values():
                self.assertEqual(mode["count"], 1)
                self.assertLessEqual(mode["cases"][0]["tokens"], 4)

    def test_inherited_forced_eos_and_min_length_cannot_override_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            fast, model = write_word_checkpoint(path, {"forced_eos_token_id": 0, "min_new_tokens": 8})
            encoded = fast("Return a program:", return_tensors="pt")
            before = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=1,
                prefix_allowed_tokens_fn=lambda *_: [2],
                eos_token_id=0,
                pad_token_id=0,
            )
            self.assertEqual(before[0, encoded["input_ids"].shape[1] :].tolist(), [0])
            report = run(str(path), 1, 1)
            for mode in ("grammar_masked_hf", "semantic_masked_hf"):
                row = report["approaches"][mode]["cases"][0]
                self.assertEqual(row["text"], "STOP")
                self.assertTrue(row["syntax_valid"])
                self.assertTrue(row["budget_exhausted"])

    def test_checkpoint_generation_defaults_change_no_output(self):
        inherited = {
            "forced_eos_token_id": 0,
            "min_new_tokens": 8,
            "suppress_tokens": [2],
            "bad_words_ids": [[2]],
            "repetition_penalty": 5.0,
            "no_repeat_ngram_size": 1,
            "num_beams": 3,
            "do_sample": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            clean, poisoned = Path(directory) / "clean", Path(directory) / "poisoned"
            write_word_checkpoint(clean, {})
            write_word_checkpoint(poisoned, inherited)
            expected, actual = run(str(clean), 2, 6), run(str(poisoned), 2, 6)
            for mode, report in expected["approaches"].items():
                for before, after in zip(report["cases"], actual["approaches"][mode]["cases"], strict=True):
                    with self.subTest(mode=mode):
                        self.assertEqual(
                            {key: value for key, value in after.items() if key != "latency_ms"},
                            {key: value for key, value in before.items() if key != "latency_ms"},
                        )

    def test_half_precision_checkpoint_still_runs_in_float32(self):
        import torch
        from transformers import GPT2LMHeadModel

        from constrained_generation.beam_hf import run_beams

        original, seen = GPT2LMHeadModel.forward, []

        @wraps(original)
        def recording(model, *args, **kwargs):
            seen.append(model.dtype)
            return original(model, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            write_word_checkpoint(Path(directory), {}, dtype=torch.float16)
            for evaluate in (run, run_beams):
                seen.clear()
                with patch.object(GPT2LMHeadModel, "forward", recording):
                    evaluate(directory, 1, 1)
                self.assertEqual(set(seen), {torch.float32})

    def test_override_that_survives_isolation_stops_the_run(self):
        import torch
        from transformers import GPT2LMHeadModel

        def forces_eos(_model, input_ids, **_kwargs):
            return torch.cat((input_ids, input_ids.new_zeros((1, 1))), dim=1)

        with tempfile.TemporaryDirectory() as directory:
            write_word_checkpoint(Path(directory), {})
            with patch.object(GPT2LMHeadModel, "generate", forces_eos):
                with self.assertRaisesRegex(RuntimeError, "outside the mask"):
                    run(directory, 1, 1)


if __name__ == "__main__":
    unittest.main()
