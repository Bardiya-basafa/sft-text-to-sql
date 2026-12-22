"""Config parsing, smoke-mode isolation, and the pipeline plan."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import config_from_dict, load_config
from src.pipeline import STEPS, build_plan, select_steps

ROOT = Path(__file__).resolve().parent.parent
LORA = ROOT / "configs" / "lora_qwen05b.yaml"
QLORA = ROOT / "configs" / "qlora_qwen15b.yaml"


class TestConfig:
    @pytest.mark.parametrize("path", [LORA, QLORA])
    def test_loads_with_real_numeric_types(self, path):
        cfg = load_config(path)
        assert isinstance(cfg.train.learning_rate, float)
        assert cfg.data.train_size == 10000
        assert cfg.data.test_size == 200

    def test_rejects_an_unknown_key(self):
        raw = yaml.safe_load(LORA.read_text(encoding="utf-8"))
        raw["train"]["learning_rat"] = 0.1
        with pytest.raises(ValueError, match="learning_rat"):
            config_from_dict(raw)

    def test_rejects_a_missing_key(self):
        raw = yaml.safe_load(LORA.read_text(encoding="utf-8"))
        del raw["train"]["learning_rate"]
        with pytest.raises(ValueError, match="train"):
            config_from_dict(raw)

    def test_lora_targets_attention_and_mlp(self):
        modules = set(load_config(LORA).lora.target_modules)
        assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= modules
        assert {"gate_proj", "up_proj", "down_proj"} <= modules

    def test_runs_share_data_and_hyperparameters_for_a_fair_comparison(self):
        lora = load_config(LORA)
        qlora = load_config(QLORA)
        assert lora.data == qlora.data
        assert lora.train == qlora.train
        assert lora.lora == qlora.lora
        assert lora.seed == qlora.seed

    def test_only_qlora_quantizes_and_only_lora_merges(self):
        lora = load_config(LORA)
        qlora = load_config(QLORA)
        assert not lora.model.load_in_4bit and lora.ship.merge
        assert qlora.model.load_in_4bit and not qlora.ship.merge


class TestSmoke:
    def test_is_isolated_from_real_runs(self):
        real = load_config(LORA)
        smoke = load_config(LORA, smoke=True)
        assert smoke.run_name != real.run_name
        assert smoke.data_subdir != real.data_subdir
        assert smoke.run_subdir != real.run_subdir
        assert smoke.checkpoint_repo != real.checkpoint_repo
        assert smoke.ship.model_repo != real.ship.model_repo
        assert smoke.eval_subdir("base") != real.eval_subdir("base")

    def test_every_repo_it_can_delete_is_marked_smoke(self):
        smoke = load_config(LORA, smoke=True)
        assert "smoke" in smoke.checkpoint_repo
        assert "smoke" in smoke.ship.model_repo

    def test_is_private_and_skips_the_space(self):
        smoke = load_config(LORA, smoke=True)
        assert smoke.ship.private
        assert smoke.ship.space_repo is None

    def test_is_small(self):
        smoke = load_config(LORA, smoke=True)
        assert smoke.train.max_steps == 4
        assert smoke.data.test_size == 8


class TestPlan:
    def test_lora_covers_every_step_in_order(self):
        plan = build_plan(load_config(LORA), "lora.yaml")
        assert list(plan) == list(STEPS)
        assert all(plan[step] for step in STEPS)

    def test_merge_runs_before_the_final_eval(self):
        assert STEPS.index("merge") < STEPS.index("eval") < STEPS.index("ship")

    def test_qlora_skips_merge_and_space(self):
        plan = build_plan(load_config(QLORA), "qlora.yaml")
        assert plan["merge"] == []
        assert plan["space"] == []
        assert plan["ship"]

    def test_compare_flag_reaches_the_report(self):
        plan = build_plan(load_config(QLORA), "qlora.yaml", compare="lora.yaml")
        assert "--compare" in plan["report"][0][1]

    def test_smoke_interrupts_training_then_requires_a_resume(self):
        plan = build_plan(load_config(LORA, smoke=True), "lora.yaml")
        first, second = plan["train"]
        assert "--stop-after-steps" in first[1]
        assert "--wipe-local-checkpoints" in second[1]
        assert "--require-resume" in second[1]
        assert all("--smoke" in args for _, args in plan["train"])

    def test_smoke_without_the_hub_resumes_from_the_local_checkpoint(self):
        plan = build_plan(load_config(LORA, smoke=True), "lora.yaml", use_hub=False)
        _, second = plan["train"]
        assert "--wipe-local-checkpoints" not in second[1]
        assert "--require-resume" in second[1]

    def test_select_steps_keeps_pipeline_order(self):
        assert select_steps("train,data") == ["data", "train"]

    def test_select_steps_defaults_to_all(self):
        assert select_steps(None) == list(STEPS)

    def test_select_steps_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown"):
            select_steps("data,trian")
