import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "apps" / "ctf_hunter" / "pipeline_controller.py"
_spec = importlib.util.spec_from_file_location("ctf_pipeline_controller", MODULE_PATH)
_module = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)

PipelineController = _module.PipelineController
PipelineStage = _module.PipelineStage


def test_ctf_stage_order_advances_to_completed():
    pipeline = PipelineController(intelligence_store=None)
    run_id = "run-stage-order"

    stage = pipeline.get_current_stage(run_id)
    assert stage == PipelineStage.RECON

    stage = pipeline.advance_stage(run_id, stage)
    assert stage == PipelineStage.PLANNING

    stage = pipeline.advance_stage(run_id, stage)
    assert stage == PipelineStage.ATTACK

    stage = pipeline.advance_stage(run_id, stage)
    assert stage == PipelineStage.FLAG_VERIFY

    stage = pipeline.advance_stage(run_id, stage)
    assert stage == PipelineStage.COMPLETED


def test_attack_stage_advances_when_flag_candidate_exists():
    pipeline = PipelineController(intelligence_store=None)
    run_id = "run-flag-fastpath"

    pipeline.enter_stage(run_id, PipelineStage.ATTACK)
    should_advance = pipeline.should_advance(
        run_id,
        PipelineStage.ATTACK,
        flag_candidates_count=1,
    )
    assert should_advance is True
