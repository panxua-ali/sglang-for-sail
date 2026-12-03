# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression checks for performance routing through Recipe CI."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import recipe_select
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODEL = "deepseek-v4.1-flash-1017"
SHA = "a" * 40


def workflow(name):
    return yaml.load(
        (ROOT / ".github/workflows" / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def step(job, step_id):
    return next(item for item in job["steps"] if item.get("id") == step_id)


class PerformanceWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nightly = workflow("nightly-test-ppu.yml")
        cls.pr = workflow("pr-test-ppu.yml")

    def test_dispatch_default_and_collection_to_tier(self):
        inputs = self.nightly["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["collection"]["default"], "ptg")
        self.assertEqual(inputs["collection"]["options"], ["ptg", "e2e-perf"])
        self.assertEqual(
            self.nightly["env"]["TIER"],
            "${{ inputs.collection == 'e2e-perf' && 'e2e-perf' || inputs.tier || 'model_sanity' }}",
        )
        call = self.nightly["on"]["workflow_call"]["inputs"]
        self.assertEqual(call["tier"]["default"], "model_sanity")
        self.assertNotIn("collection", call)

    def test_single_perf_owner_shares_build_and_preserves_sanity(self):
        jobs = self.pr["jobs"]
        perf = jobs["ppu-e2e-perf"]
        fast = jobs["ppu-fast-sanity"]
        self.assertEqual(perf["uses"], fast["uses"])
        self.assertEqual(perf["with"]["tier"], "e2e-perf")
        for key in ("ref", "skip_wheel_build", "wheel_artifact_id"):
            self.assertEqual(perf["with"][key], fast["with"][key])
        self.assertEqual(perf["permissions"], fast["permissions"])
        self.assertEqual(perf["secrets"], fast["secrets"])
        self.assertEqual(jobs["pr-gate-perf"]["with"]["label"], "run-ci-ppu-e2e-perf")
        self.assertIn(
            "github.event.label.name == 'run-ci-ppu-e2e-perf'",
            jobs["pr-gate-perf"]["if"],
        )
        self.assertNotIn("e2e-perf", fast["with"]["tier"])
        self.assertNotIn(
            "e2e-perf", self.nightly["jobs"]["pr-gate"]["if"].split("fromJSON")[1]
        )
        self.assertIn(
            "needs.pr-gate-perf.outputs.sha == needs.check-changes.outputs.source-sha",
            perf["if"],
        )
        for name in ("ppu-ci-selftest", "ppu-build", "ppu-cluster-config"):
            self.assertIn("!cancelled()", jobs[name]["if"])
        for event in ("labeled", "synchronize", "reopened"):
            self.assertIn(event, self.pr["on"]["pull_request_target"]["types"])

    def test_selector_normal_4x8_and_safe_invalid_entry(self):
        self.assertEqual(
            recipe_select.select("e2e-perf"),
            {"include": [{"model": MODEL, "ppu_count": 8, "nnodes": 4}]},
        )
        with mock.patch.object(
            recipe_select,
            "resolve_recipe",
            side_effect=ValueError("private raw command"),
        ):
            selected = recipe_select.select("e2e-perf", MODEL)
        self.assertEqual(
            selected, {"include": [{"model": MODEL, "validation_error": True}]}
        )
        self.assertNotIn("private", json.dumps(selected))

    def test_plan_routes_perf_without_multinode_approval_and_binds_sha(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        matrix = {
            "include": [
                {"model": MODEL, "ppu_count": 8, "nnodes": 4},
                {"model": "invalid-selected", "validation_error": True},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            (scripts / "recipe_image.py").write_text(
                "# Input validation is mocked.\n", encoding="utf-8"
            )
            (scripts / "recipe_select.py").write_text(
                "import json, os, sys\n"
                "assert sys.argv[1] == os.environ['TIER']\n"
                "assert '--topology' not in sys.argv\n"
                f"print({json.dumps(matrix)!r})\n",
                encoding="utf-8",
            )
            (root / "git").write_text(
                f"#!/bin/sh\nprintf '%s\\n' '{SHA}'\n", encoding="utf-8"
            )
            (root / "git").chmod(0o700)
            out = root / "out"
            env = {
                **os.environ,
                "PATH": f"{root}:{os.environ['PATH']}",
                "TIER": "e2e-perf",
                "APPROVED_SHA": SHA,
                "MULTINODE_APPROVED": "false",
                "MULTINODE_APPROVED_SHA": "",
                "INPUT_REF": "",
                "INPUT_TARGET_REF": "",
                "MODEL_FILTER": "",
                "HARDWARE_FILTER": "",
                "IMAGE_TAG": "",
                "IMAGE_DIGEST": "",
                "PR_HEAD": SHA,
                "PR_NUMBER": "",
                "EVENT_NAME": "pull_request_target",
                "EVENT_ACTION": "labeled",
                "TRIGGER_LABEL": "run-ci-ppu-e2e-perf",
                "SKIP_BUILD": "true",
                "WHEEL_ID": "123",
                "WHEEL_RUN": "",
                "GITHUB_RUN_ID": "456",
                "GITHUB_OUTPUT": str(out),
            }
            result = subprocess.run(
                ["bash", "-c", run],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
            self.assertEqual(outputs["tier"], "e2e-perf")
            self.assertEqual(outputs["source"], SHA)
            self.assertEqual(
                json.loads(outputs["multinode_models"])["include"],
                matrix["include"][:1],
            )
            self.assertEqual(
                json.loads(outputs["models"])["include"], matrix["include"][1:]
            )
            for update in (
                {"APPROVED_SHA": "b" * 40},
                {"TIER": "model_sanity", "MODEL_FILTER": MODEL},
            ):
                result = subprocess.run(
                    ["bash", "-c", run],
                    cwd=root,
                    env={**env, **update},
                    capture_output=True,
                    timeout=10,
                )
                self.assertNotEqual(
                    result.returncode, 0, (update, result.stdout, result.stderr)
                )

    def test_existing_multinode_slot_eval_skip_and_checked_public_only(self):
        jobs = self.nightly["jobs"]
        multi = jobs["recipe-sanity-multinode"]
        self.assertIn("'E2E Performance'", multi["name"])
        self.assertIn("${{ matrix.nnodes }}x8", multi["name"])
        self.assertEqual(multi["strategy"]["max-parallel"], "1")
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes || 2 }}")
        self.assertEqual(
            multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count || 8 }}"
        )
        self.assertEqual(multi["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "true")
        self.assertEqual(multi["runs-on"], jobs["recipe-sanity"]["runs-on"])
        self.assertIn("needs.plan.outputs.tier == 'e2e-perf'", multi["if"])
        self.assertIn(
            "needs.pr-gate-multinode.outputs.sha == needs.plan.outputs.source-sha",
            multi["if"],
        )
        self.assertIn("inputs.collection != 'e2e-perf'", jobs["evalscope-wheels"]["if"])
        for name in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            job = jobs[name]
            cluster = step(job, "cluster")["run"]
            result = subprocess.run(
                ["bash", "-c", cluster],
                env={**os.environ, "RECIPE_VALIDATION_ERROR": "true"},
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(
                result.stdout,
                "::error::Selected recipe validation failed before allocation\n",
            )
            evidence = step(job, "evidence")["run"]
            for marker in (
                "--verify-only",
                'record.get("source_sha")',
                'record.get("tier")',
                'record.get("outcome") != "pass"',
            ):
                self.assertIn(marker, evidence)
            uploads = [
                s for s in job["steps"] if s.get("uses") == "actions/upload-artifact@v4"
            ]
            self.assertEqual(
                [s["with"]["path"] for s in uploads], ["ppu-public/recipe.json"]
            )
            evaluator = next(
                s
                for s in job["steps"]
                if s.get("name") == "Fetch the isolated evaluator wheelhouse"
            )
            self.assertIn("needs.plan.outputs.tier != 'e2e-perf'", evaluator["if"])
            self.assertIn("cleanup_recipe_cluster.sh", str(job["steps"]))
        for filename in (
            "run_recipe_cluster.sh",
            "run_recipe_pod.sh",
            "recipe_container.sh",
        ):
            text = (ROOT / "scripts/ci/ppu" / filename).read_text()
            self.assertIn("fast_sanity|model_sanity|e2e-perf", text)
            self.assertNotIn("ppu_e2e_runner", text)
        container = (ROOT / "scripts/ci/ppu/recipe_container.sh").read_text()
        self.assertIn("validate --all --require-sglang-parser", container)
        self.assertIn('"${2:-}" == model_sanity', container)
        self.assertIn('executor / "recipe_runner.py"', container)
        self.assertIn("HF_HUB_OFFLINE=1", container)
        self.assertIn("sglang-recipe-hf-home.XXXXXX", container)
        cluster = (ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text()
        self.assertNotIn("import yaml", cluster)
        self.assertNotIn("from ppu_recipe", cluster)

    def test_finish_preserves_valid_execution_but_rejects_invalid_or_missing_attempt(
        self,
    ):
        run = step(self.nightly["jobs"]["recipe-sanity-finish"], "summary")["run"]
        with tempfile.TemporaryDirectory() as directory:
            env = {
                **os.environ,
                "GITHUB_OUTPUT": str(Path(directory) / "out"),
                "SINGLE_RESULT": "skipped",
                "E810_RESULT": "skipped",
                "MULTI_RESULT": "success",
                "HAS_SINGLE": "false",
                "HAS_810E": "false",
                "HAS_MULTI": "true",
            }
            for update, expected in (
                ({}, 0),
                ({"SINGLE_RESULT": "failure", "HAS_SINGLE": "true"}, 1),
                ({"MULTI_RESULT": "skipped"}, 1),
            ):
                result = subprocess.run(
                    ["bash", "-c", run],
                    env={**env, **update},
                    capture_output=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, expected)

        run = self.pr["jobs"]["pr-test-ppu-finish"]["steps"][0]["run"]
        for fast, perf in ((True, False), (False, True), (True, True)):
            needs = {
                key: {"result": "success"}
                for key in (
                    "check-changes",
                    "ppu-ci-selftest",
                    "ppu-build",
                    "ppu-cluster-config",
                )
            }
            for enabled, keys in (
                (fast, ("pr-gate", "ppu-fast-sanity")),
                (perf, ("pr-gate-perf", "ppu-e2e-perf")),
            ):
                needs.update(
                    {
                        key: {"result": "success" if enabled else "skipped"}
                        for key in keys
                    }
                )
            env = {
                **os.environ,
                "NEEDS_JSON": json.dumps(needs),
                "PREFLIGHT_ONLY": "false",
                "FAST_APPROVED": str(fast).lower(),
                "PERF_APPROVED": str(perf).lower(),
                "SANITY_RESULT": "success" if fast else "",
                "PERF_RESULT": "success" if perf else "",
                "PPU_IN_SCOPE": "true",
            }
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", run],
                env=env,
                capture_output=True,
                timeout=5,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            if perf:
                result = subprocess.run(
                    ["bash", "-e", "-o", "pipefail", "-c", run],
                    env={**env, "PERF_RESULT": ""},
                    capture_output=True,
                    timeout=5,
                )
                self.assertNotEqual(
                    result.returncode, 0, (fast, perf, result.stdout, result.stderr)
                )


if __name__ == "__main__":
    unittest.main()
