"""CPU-only checks that generation delegates token control to the native runtime."""

import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location(
    "asm_tiny_cli", Path(__file__).resolve().parents[1] / "tools/asm_tiny_cli.py"
)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class NativeGenerationRoutingTests(unittest.TestCase):
    def setUp(self):
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)

    def test_default_generate_runs_once_for_the_entire_request(self):
        args = cli.make_parser().parse_args(
            ["nanochat-generate", "--tokens", "4,5", "--max-new-tokens", "4",
             "--sample", "--top-k", "7", "--temperature", "0.8", "--seed", "9",
             "--skip-reference-checks", "--show-steps"]
        )
        with mock.patch.object(cli, "require_cuda_preflight"), \
             mock.patch.object(cli, "launch_nanochat_generate", return_value=([4, 5], [6, 7, 8, 9])) as generate, \
             mock.patch.object(cli, "launch_nanochat_infer", side_effect=AssertionError("Python token loop")), \
             mock.patch.object(cli, "top_k", side_effect=AssertionError("Python token selection")):
            args.func(args)
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args, ([4, 5],))
        options = generate.call_args.kwargs
        self.assertIsNone(options["kv_decode"])
        self.assertEqual(options["max_new_tokens"], 4)
        self.assertEqual(options["seed"], 9)
        self.assertEqual(options["top_k"], 7)
        self.assertEqual(options["temperature"], 0.8)
        self.assertTrue(options["sample"])
        self.assertTrue(options["skip_reference_checks"])

    def test_interactive_prompt_runs_once_per_submitted_prompt(self):
        # The former tiny Python prompt command is now an alias of the native path.
        args = cli.make_parser().parse_args(["prompt", "--max-new-tokens", "4", "--seed", "17"])
        with mock.patch.object(cli, "require_cuda_preflight"), \
             mock.patch.object(cli, "nanochat_bounded_prompt_rows", return_value=8), \
             mock.patch("builtins.input", side_effect=["hello", "again", "/quit"]), \
             mock.patch.object(cli, "encode_nanochat_text", side_effect=[[1, 2], [3]]), \
             mock.patch.object(cli, "launch_nanochat_generate", return_value=([1, 2], [4, 5, 6, 7])) as generate, \
             mock.patch.object(cli, "launch_nanochat_infer", side_effect=AssertionError("Python token loop")), \
             mock.patch.object(cli, "top_k", side_effect=AssertionError("Python token selection")):
            args.func(args)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual([call.args[0] for call in generate.call_args_list], [[1, 2], [3]])
        self.assertTrue(all(call.kwargs["max_new_tokens"] == 4 for call in generate.call_args_list))
        self.assertTrue(all(call.kwargs["seed"] == 17 for call in generate.call_args_list))

    def launch(self, *, rows=8, tokens=None, **options):
        with mock.patch.object(cli, "validate_nanochat_tokens_for_profile"), \
             mock.patch.object(cli, "nanochat_bounded_prompt_rows", return_value=rows), \
             mock.patch.object(cli, "padded_nanochat_profile_vocab_size", return_value=64), \
             mock.patch.object(cli, "read_d24_generated_tokens", return_value=[6, 7, 8, 9]), \
             mock.patch.object(Path, "exists", return_value=False), \
             mock.patch.object(cli, "run") as run:
            result = cli.launch_nanochat_generate(
                [4, 5] if tokens is None else tokens,
                benchmark_prefix="test_profile", frontier_source_suffix="trained2",
                max_new_tokens=4, verbose=False, **options
            )
        return result, run.call_args_list

    def test_auto_mode_prefers_incremental_decode_and_checks_output(self):
        result, calls = self.launch()
        self.assertEqual(result[1], [6, 7, 8, 9])
        self.assertEqual(len(calls), 2)
        runtime_env = calls[0].kwargs["env"]
        self.assertEqual(runtime_env["D24_GENERATION_KV_DECODE"], "1")
        self.assertEqual(runtime_env["D24_GENERATION_PROMPT_LEN"], "2")
        self.assertEqual(runtime_env["D24_GENERATION_TOP_K"], "1")
        self.assertEqual(runtime_env["D24_FRONTIER_SOURCE_SUFFIX"], "trained2")
        self.assertEqual(calls[1].args[0][1], "tools/check_nanochat_generation.py")

    def test_auto_mode_uses_native_replay_for_a_long_bounded_request(self):
        with mock.patch.dict(cli.os.environ, {"D24_GENERATION_KV_DECODE": "1", "D24_GENERATION_BF16": "1"}):
            _, calls = self.launch(rows=2, skip_reference_checks=True)
        # One launch of the native executable, with no reference checker requested.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].kwargs["env"]["D24_GENERATION_KV_DECODE"], "0")
        self.assertEqual(calls[0].kwargs["env"]["D24_GENERATION_BF16"], "0")

    def test_explicit_replay_is_still_one_native_request(self):
        _, calls = self.launch(kv_decode=False, skip_reference_checks=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].kwargs["env"]["D24_GENERATION_KV_DECODE"], "0")

    def test_full_context_and_forced_decode_reject_overflow_before_launch(self):
        for options in ({"context_mode": "full"}, {"kv_decode": True}, {"bf16": True}):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.launch(rows=2, **options)

    def test_runtime_sampling_parameters_and_bf16_are_forwarded(self):
        _, calls = self.launch(sample=True, top_k=5, temperature=0.7, seed=123, bf16=True)
        env = calls[0].kwargs["env"]
        self.assertEqual(env["D24_GENERATION_SAMPLE"], "1")
        self.assertEqual(env["D24_GENERATION_TOP_K"], "5")
        self.assertEqual(env["D24_GENERATION_TEMPERATURE"], "0.7")
        self.assertEqual(env["D24_GENERATION_SEED"], "123")
        self.assertEqual(env["D24_GENERATION_BF16"], "1")

    def test_nonfinite_temperature_and_out_of_range_runtime_top_k_are_rejected(self):
        for options in ({"temperature": float("nan")}, {"temperature": float("inf")},
                        {"temperature": 0}, {"sample": True, "top_k": 65}):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.launch(**options)


class NativeTrainingRoutingTests(unittest.TestCase):
    def test_train_builds_once_then_executes_the_native_process(self):
        args = cli.make_parser().parse_args(
            ["nanochat-train-loop", "--benchmark-prefix", "native_byte_small", "--steps", "3"]
        )
        binary = str(cli.ROOT / "build/native_train_native_byte_small")
        for name, value in (("D24_DATALOADER_SHARD", "corpus_i32.bin"),
                            ("D24_DATALOADER_SHARDS", "a_i32.bin,b_i32.bin")):
            with self.subTest(variable=name), \
                 mock.patch.dict(cli.os.environ, {name: value}, clear=True), \
                 mock.patch.object(cli, "run") as run, \
                 mock.patch.object(cli.os, "chdir") as chdir, \
                 mock.patch.object(cli.os, "execvp") as execvp:
                args.func(args)
                run.assert_called_once_with([
                    "bash", "build/build_native_train.sh", "native_byte_small", "3", binary,
                ])
                chdir.assert_called_once_with(cli.ROOT)
                execvp.assert_called_once_with("flock", [
                    "flock", "--no-fork", "tests/benchmark_schedule/.native_runtime.lock", binary,
                ])

    def test_missing_real_data_is_rejected_before_build(self):
        args = cli.make_parser().parse_args(["nanochat-train-loop"])
        for environment in ({}, {"D24_DATALOADER_SHARD": "", "D24_DATALOADER_SHARDS": "  "}):
            with self.subTest(environment=environment), \
                 mock.patch.dict(cli.os.environ, environment, clear=True), \
                 mock.patch.object(cli, "run") as run, \
                 mock.patch.object(cli.os, "execvp") as execvp, \
                 self.assertRaisesRegex(SystemExit, "requires explicit D24_DATALOADER_SHARD"):
                args.func(args)
            run.assert_not_called()
            execvp.assert_not_called()

    def test_explicit_data_preserves_custom_output_and_locked_exec(self):
        args = cli.make_parser().parse_args(
            ["nanochat-train-loop", "--output", "build/custom-native-train"]
        )
        with mock.patch.dict(cli.os.environ, {"D24_DATALOADER_SHARD": "corpus_i32.bin"}, clear=True), \
             mock.patch.object(cli, "run") as run, \
             mock.patch.object(cli.os, "chdir"), \
             mock.patch.object(cli.os, "execvp") as execvp:
            args.func(args)
        binary = str(cli.ROOT / "build/custom-native-train")
        self.assertEqual(run.call_args.args[0][-1], binary)
        self.assertEqual(execvp.call_args.args[1][-1], binary)

    def test_legacy_per_step_flags_require_the_explicit_diagnostic_command(self):
        parser = cli.make_parser()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser.parse_args(["nanochat-train-loop", "--train-text", "example", "--adamw-check"])
        self.assertEqual(error.exception.code, 2)
        diagnostic = parser.parse_args(
            ["nanochat-staged-check", "--train-text", "example", "--adamw-check"]
        )
        self.assertIs(diagnostic.func, cli.cmd_nanochat_staged_check)

    def test_invalid_training_steps_do_not_build(self):
        args = cli.make_parser().parse_args(["nanochat-train-loop", "--steps", "0"])
        with mock.patch.object(cli, "run") as run, self.assertRaises(SystemExit):
            args.func(args)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
