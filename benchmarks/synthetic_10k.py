"""Deterministic 10,000-memory synthetic corpus for retrieval experiments.

The corpus is generated from a fixed seed. Gold evidence and paths are kept in
separate truth records; the BM25 index receives only memory IDs/text and query
strings. This is a retrieval benchmark, not a logical proof engine.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

SEED = 20261019
DEFAULT_CORPUS_SIZE = 10_000
SCENARIOS_PER_TYPE = 50
SCENARIO_TYPES = ("direct", "multi_hop", "joint_evidence", "multiple_paths")


def build_benchmark(
    *,
    seed: int = SEED,
    corpus_size: int = DEFAULT_CORPUS_SIZE,
    scenarios_per_type: int = SCENARIOS_PER_TYPE,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    """Return memories, queries, and separately held-out truth metadata."""
    if corpus_size < 100:
        raise ValueError("corpus_size must be at least 100")
    if scenarios_per_type < 1:
        raise ValueError("scenarios_per_type must be positive")

    rng = random.Random(seed)
    total_scenarios = scenarios_per_type * len(SCENARIO_TYPES)
    persons = [f"P{i:04d}" for i in range(total_scenarios)]
    buildings = [f"B{i:04d}" for i in range(total_scenarios)]
    memories: list[dict[str, str]] = []
    queries: list[dict[str, str]] = []
    truth: list[dict[str, Any]] = []
    next_memory_number = 1

    def add_memory(text: str) -> str:
        nonlocal next_memory_number
        memory_id = f"M{next_memory_number:06d}"
        next_memory_number += 1
        memories.append({"id": memory_id, "text": text})
        return memory_id

    # Gold facts and proof/path labels are separate from the retrieval input.
    scenario_index = 0
    for scenario_type in SCENARIO_TYPES:
        for _ in range(scenarios_per_type):
            person = persons[scenario_index]
            building = buildings[scenario_index]
            suffix = f"{scenario_index:04d}"
            query_id = f"Q{scenario_index:04d}"
            query_text = f"person {person} building {building} work location relationship"
            paths: list[list[str]]

            if scenario_type == "direct":
                gold_id = add_memory(
                    f"Person {person} office location is building {building}. "
                    f"人员 {person} 的办公地点登记为建筑 {building}。"
                )
                paths = [[gold_id]]

            elif scenario_type == "multi_hop":
                workstation = f"W{suffix}"
                first = add_memory(
                    f"Person {person} uses workstation {workstation}. "
                    f"人员 {person} 使用工位 {workstation}。"
                )
                second = add_memory(
                    f"Workstation {workstation} is located in building {building}. "
                    f"工位 {workstation} 位于建筑 {building}。"
                )
                paths = [[first, second]]

            elif scenario_type == "joint_evidence":
                project = f"J{suffix}"
                credential = f"C{suffix}"
                first = add_memory(
                    f"Person {person} is assigned to project {project}. "
                    f"人员 {person} 被分配到项目 {project}。"
                )
                second = add_memory(
                    f"Person {person} holds credential {credential}. "
                    f"人员 {person} 持有凭证 {credential}。"
                )
                third = add_memory(
                    f"Project {project} and credential {credential} jointly authorize "
                    f"access to building {building}. "
                    f"项目 {project} 与凭证 {credential} 联合授权进入建筑 {building}。"
                )
                paths = [[first, second, third]]

            else:  # multiple_paths
                workstation = f"W{suffix}"
                project = f"J{suffix}"
                path1_first = add_memory(
                    f"Person {person} uses workstation {workstation}. "
                    f"人员 {person} 使用工位 {workstation}。"
                )
                path1_second = add_memory(
                    f"Workstation {workstation} is located in building {building}. "
                    f"工位 {workstation} 位于建筑 {building}。"
                )
                path2_first = add_memory(
                    f"Person {person} leads project {project}. "
                    f"人员 {person} 负责项目 {project}。"
                )
                path2_second = add_memory(
                    f"Project {project} has its office in building {building}. "
                    f"项目 {project} 的办公室位于建筑 {building}。"
                )
                paths = [[path1_first, path1_second], [path2_first, path2_second]]

            gold_ids = sorted({memory_id for path in paths for memory_id in path})
            queries.append({"id": query_id, "text": query_text})
            truth.append(
                {
                    "query_id": query_id,
                    "scenario_type": scenario_type,
                    "person_id": person,
                    "building_id": building,
                    "gold_evidence_ids": gold_ids,
                    "gold_paths": paths,
                    "note": "Gold labels are used only by the evaluator, never by BM25 retrieval.",
                }
            )

            # Hard negatives mention both endpoints but do not assert the target relation.
            for hard_index in range(5):
                ticket = f"H{scenario_index:04d}{hard_index}"
                add_memory(
                    f"Unrelated maintenance ticket {ticket} mentions person {person} "
                    f"and building {building}, but establishes no relationship between them. "
                    f"维修工单 {ticket} 分别提及人员 {person} 和建筑 {building}，"
                    f"但没有证明两者存在关系。"
                )
            scenario_index += 1

    generic_target = corpus_size - len(memories)
    if generic_target < 0:
        raise ValueError(
            f"corpus_size={corpus_size} is too small for the generated gold and hard-negative facts "
            f"({len(memories)} records)"
        )

    report_templates = (
        "Person {person} submitted inventory report {report}; no office location was recorded.",
        "Building {building} has maintenance ticket {report}; the ticket contains no personnel assignment.",
        "Meeting note {report} mentions person {person} and building {building} in unrelated sections.",
        "Project {project} changed schedule in report {report}; no location inference is supported.",
        "Badge {credential} was renewed in report {report}; the document does not identify an office.",
        "Workstation {workstation} passed a hardware check in report {report}; no person was assigned.",
        "Archive entry {report} records routine logistics and does not establish a person-building relation.",
        "Person {person} reviewed supply request {report}; the request says nothing about building access.",
    )
    for i in range(generic_target):
        mode = rng.random()
        person = rng.choice(persons)
        building = rng.choice(buildings)
        values = {
            "person": person,
            "building": building,
            "report": f"R{i:05d}",
            "project": f"J{rng.randrange(total_scenarios):04d}",
            "credential": f"C{rng.randrange(total_scenarios):04d}",
            "workstation": f"W{rng.randrange(total_scenarios):04d}",
        }
        if mode < 0.30:
            template = report_templates[0]
        elif mode < 0.60:
            template = report_templates[1]
        elif mode < 0.78:
            template = report_templates[2]
        elif mode < 0.86:
            template = report_templates[3]
        elif mode < 0.92:
            template = report_templates[4]
        elif mode < 0.97:
            template = report_templates[5]
        elif mode < 0.99:
            template = report_templates[6]
        else:
            template = report_templates[7]
        add_memory(template.format(**values))

    rng.shuffle(memories)
    assert len(memories) == corpus_size, (len(memories), corpus_size)
    assert len({item["id"] for item in memories}) == corpus_size
    return memories, queries, truth


def export_benchmark(
    output_dir: str | Path,
    memories: list[dict[str, str]],
    queries: list[dict[str, str]],
    truth: list[dict[str, Any]],
    *,
    seed: int = SEED,
) -> None:
    """Export reproducible inputs; truth remains a separate file."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "memories.jsonl").open("w", encoding="utf-8") as handle:
        for record in memories:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for record in queries:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output / "truth.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"seed": seed, "truth": truth},
            handle,
            ensure_ascii=False,
            indent=2,
        )
