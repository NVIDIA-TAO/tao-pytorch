# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-architecture gear steps (SDD Model Gear): fit ladder, NAS controller, distill, score, Pareto
pick, quantize, export. The deployment steps live in the deploy gear's rules (khai-deploy).

The teacher is the run spec's ``checkpoint`` slot (the best of the data-gear run it continues, or the
model the user brought). Decisions (``search_student`` with the rule strategy, ``keep_pareto``) are pure
and run in the runner (``khai_pytorch.gear.decisions.nas``); the rest run as Jobs,
the packs' ops in the operation package. Option defaults come from the step catalog.

``fit`` (the ladder's rungs on the target; its decision ``gears/model_gear/decisions/ladder`` is built)
has no component yet, so building a workflow that uses it fails (``not_implemented``). ``search_student``
checks its search method when the workflow is built.
"""

from khai.core.cv.vocab import ComponentId, Operation, Slot, StopCause, operation_component

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.runner.engine import stop_when
from khai.harness.cv.runner.gears.common.base import not_built
from khai_pytorch.gear.decisions.nas import check_method


fit = not_built(
    "fit",
    "the fit ladder's rungs (quantize.ptq_fp16 / ptq_int8 / mixed_precision / qkd, measured on "
    "the target) need a fitter component",
)
def search_student(plan, step_id, options):
    """Propose the round's students for the teacher (the checkpoint slot) in the configured space, given
    the scores of earlier rounds (``search_history``); the students slot reads them. The space's method
    is checked first.
    """
    check_method(options["space"])
    plan.add(
        step_id,
        (
            ComponentId.STUDENT_SEARCHER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "base": plan.slots[Slot.CHECKPOINT],
                "space": options["space"],
                "candidates": options["candidates"],
                "id_chars": plan.defaults["limits"]["student_id_chars"],
                "strategy": options["strategy"],
                "history": list(plan.search_history),
            },
        ),
    )
    plan.give(Slot.STUDENTS, step_id, "students")


def distill(plan, step_id, options):
    """Distill the teacher (the checkpoint slot) into the students or student of the ``of`` slot on the
    pool, validating on ``validate_on``; the ``of`` slot then reads the distilled ones.
    """
    of = options["of"]
    plan.add(
        step_id,
        (
            ComponentId.DISTILLER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "teacher": plan.slots[Slot.CHECKPOINT],
                of: plan.slots[of],
                "mode": options["mode"],
                "qkd": bool(options.get("qkd")),
                "pool": plan.dataset(options["pool"]),
                "trained": list(plan.trained),
                "validation": plan.dataset(options["validate_on"]),
                **({"epochs": options["epochs"]} if options.get("epochs") is not None else {}),
            },
        ),
    )
    plan.give(of, step_id, of)


def keep_pareto(plan, step_id, options):
    """Keep the Pareto-best students of the scores and the search history; the student slot reads the
    pick, and the rounds stop (``pareto_converged``) once the front stops improving for ``patience``
    rounds.
    """
    plan.add(
        step_id,
        (
            ComponentId.PARETO_SELECTOR,
            {
                "schema_version": SCHEMA_VERSION,
                "scores": plan.slots[Slot.SCORES],
                "history": list(plan.search_history[:-1]),
                "kpi": plan.kpi,
                "patience": options["patience"],
            },
        ),
        [stop_when(["improved"], False, StopCause.PARETO_CONVERGED)],
    )
    plan.give(Slot.STUDENT, step_id, "student")


def quantize(plan, step_id, options):
    """Quantize the chosen student to ``precision``, calibrating on ``calibrate_on``; the student slot
    then reads the quantized one.
    """
    plan.add(
        step_id,
        (
            ComponentId.QUANTIZER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "student": plan.slots[Slot.STUDENT],
                "precision": options["precision"],
                "calibration": plan.dataset(options["calibrate_on"]),
            },
        ),
    )
    plan.give(Slot.STUDENT, step_id, "student")


def export(plan, step_id, options):
    """Export a checkpoint (``of``; a quantized one exports its Q/DQ nodes) with the bound model's
    ``export.<model>``: ONNX graphs and ``export.json``; the exported slot then reads the result
    (``components.Exported``: the metadata and every file it lists).
    """
    plan.add(
        step_id,
        (
            operation_component(Operation.EXPORT, plan.binding.model),
            {"schema_version": SCHEMA_VERSION, "checkpoint": plan.slots[options["of"]]},
        ),
    )
    plan.give(Slot.EXPORTED, step_id)
