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
                    f"äººå‘˜ {person} çš„åŠå…¬åœ°ç‚¹ç™»è®°ä¸ºå»ºç­‘ {building}ã€‚"
                )
                paths = [[gold_id]]

            elif scenario_type == "multi_hop":
                workstation = f"W{suffix}"
                first = add_memory(
                    f"Person {person} uses workstation {workstation}. "
                    f"äººå‘˜ {person} ä½¿ç”¨å·¥ä½ {workstation}ã€‚"
                )
                second = add_memory(
                    f"Workstation {workstation} is located in building {building}. "
                    f"å·¥ä½ {workstation} ä½äºå»ºç­‘ {building}ã€‚"
                )
                paths = [[first, second]]

            elif scenario_type == "joint_evidence":
                project = f"J{suffix}"
                credential = f"C{suffix}"
                first = add_memory(
                    f"Person {person} is assigned to project {project}. "
                    f"äººå‘˜ {person} è¢«åˆ†é…åˆ°é¡¹ç›® {project}ã€‚"
                )
                second = add_memory(
                    f"Person {person} holds credential {credential}. "
                    f"äººå‘˜ {person} æŒæœ‰å‡­è¯ {credential}ã€‚"
                )
                third = add_memory(
                    f"Project {project} and credential {credential} jointly authorize "
                    f"access to building {building}. "
                    f"é¡¹ç›® {project} ä¸å‡­è¯ {credential} è”åˆæˆæƒè¿›å…¥å»ºç­‘ {building}ã€‚"
                )
                paths = [[first, second, third]]

            else:  # multiple_paths
                workstation = f"W{suffix}"
                project = f"J{suffix}"
                path1_first = add_memory(
                    f"Person {person} uses workstation {workstation}. "
                    f"äººå‘˜ {person} ä½¿ç”¨å·¥ä½ {workstation}ã€‚"
                )
                path1_second = add_memory(
                    f"Workstation {workstation} is located in building {building}. "
                    f"å·¥ä½ {workstation} ä½äºå»ºç­‘ {building}ã€‚"
                )
                path2_first = add_memory(
                    f"Person {person} leads project {project}. "
                    f"äººå‘˜ {person} è´Ÿè´£é¡¹ç›® {project}ã€‚"
                )
                path2_second = add_memory(
                    f"Project {project} has its office in building {building}. "
                    f"é¡¹ç›® {project} çš„åŠå…¬å®¤ä½äºå»ºç­‘ {building}ã€‚"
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
                    f"ç»´ä¿®å·¥å• {ticket} åˆ†åˆ«æåŠäººå‘˜ {person} å’Œå»ºç­‘ {building}ï¼Œ"
                    f"ä½†æ²¡æœ‰è¯æ˜ä¸¤è€…å­˜ç*9alùìîøà ˆ‚ˆ
BˆØÙ[˜\š[×Ú[™^
ÏHB‚ˆÙ[™\šX×İ\™Ù]HÛÜœ\×ÜÚ^™HH[ŠY[[ÜšY\ÊBˆYˆÙ[™\šX×İ\™Ù]‚ˆ˜Z\ÙH˜[YQ\œ›ÜŠˆˆ˜ÛÜœ\×ÜÚ^™O^ØÛÜœ\×ÜÚ^™_H\ÈÛÈÛX[›ÜˆHÙ[™\˜]YÛÛ[™\™[™YØ]]™H˜XİÈ‚ˆˆŠÛ[ŠY[[ÜšY\Ê_H™XÛÜ™ÊH‚ˆ
B‚ˆ™\Üİ[\]\ÈH
ˆ”\œÛÛˆÜ\œÛÛŸHİX›Z]Y[™[ÜH™\ÜÜ™\ÜNÈ›ÈÙ™šXÙHØØ][ÛˆØ\È™XÛÜ™Yˆ‹ˆZ[[™ÈØZ[[™ßH\ÈXZ[[˜[˜ÙHXÚÙ]Ü™\ÜNÈHXÚÙ]ÛÛZ[œÈ›È\œÛÛ›™[\ÜÚYÛ›Y[ˆ‹ˆ“YY][™È›İHÜ™\ÜHY[[ÛœÈ\œÛÛˆÜ\œÛÛŸH[™Z[[™ÈØZ[[™ßH[ˆ[œ™[]YÙXİ[ÛœËˆ‹ˆ”›Ú™XİÜ›Ú™XİHÚ[™ÙYØÚY[H[ˆ™\ÜÜ™\ÜNÈ›ÈØØ][Ûˆ[™™\™[˜ÙH\Èİ\ÜYˆ‹ˆ˜YÙHØÜ™Y[X[HØ\È™[™]ÙY[ˆ™\ÜÜ™\ÜNÈHØİ[Y[Ù\È›İY[YH[ˆÙ™šXÙKˆ‹ˆ•ÛÜšÜİ][ÛˆİÛÜšÜİ][ÛŸH\ÜÙYH\™Ø\™HÚXÚÈ[ˆ™\ÜÜ™\ÜNÈ›È\œÛÛˆØ\È\ÜÚYÛ™Yˆ‹ˆ\˜Ú]™H[HÜ™\ÜH™XÛÜ™È›İ][™HÙÚ\İXÜÈ[™Ù\È›İ\İX›\ÚH\œÛÛ‹XZ[[™È™[][Û‹ˆ‹ˆ”\œÛÛˆÜ\œÛÛŸH™]šY]ÙYİ\H™\]Y\İÜ™\ÜNÈH™\]Y\İØ^\È›İ[™ÈX›İ]Z[[™ÈXØÙ\ÜËˆ‹ˆ
Bˆ›ÜˆH[ˆ˜[™ÙJÙ[™\šX×İ\™Ù]
N‚ˆ[ÙHH›™Ëœ˜[™ÛJ
Bˆ\œÛÛˆH›™Ë˜ÚÚXÙJ\œÛÛœÊBˆZ[[™ÈH›™Ë˜ÚÚXÙJZ[[™ÜÊBˆ˜[Y\ÈHÂˆœ\œÛÛˆˆ\œÛÛ‹ˆ˜Z[[™ÈˆZ[[™Ëˆœ™\Üˆˆ”ÚNŒYH‹ˆœ›Ú™Xİˆˆ’Ü›™Ëœ˜[™˜[™ÙJİ[ÜØÙ[˜\š[ÜÊNŒH‹ˆ˜Ü™Y[X[ˆˆŞÜ›™Ëœ˜[™˜[™ÙJİ[ÜØÙ[˜\š[ÜÊNŒH‹ˆÛÜšÜİ][Ûˆˆˆ•ŞÜ›™Ëœ˜[™˜[™ÙJİ[ÜØÙ[˜\š[ÜÊNŒH‹ˆBˆYˆ[ÙHŒÌ‚ˆ[\]HH™\Üİ[\]\ÖÌBˆ[Yˆ[ÙHŒ‚ˆ[\]HH™\Üİ[\]\ÖÌWBˆ[Yˆ[ÙHÎ‚ˆ[\]HH™\Üİ[\]\ÖÌ—Bˆ[Yˆ[ÙH‚ˆ[\]HH™\Üİ[\]\ÖÌ×Bˆ[Yˆ[ÙHL‚ˆ[\]HH™\Üİ[\]\ÖÍBˆ[Yˆ[ÙHMÎ‚ˆ[\]HH™\ÜÙ[\]\ÖÍWBˆ[Yˆ[ÙHNN‚ˆ[\]HH™\Üİ[\]\ÖÍ—Bˆ[ÙN‚ˆ[\]HH™\Üİ[\]\ÖÍ×BˆYÛY[[ÜJ[\]K™›Ü›X]

Š˜[Y\ÊJB‚ˆ›™ËœÚY™›JY[[ÜšY\ÊBˆ\ÜÙ\[ŠY[[ÜšY\ÊHOHÛÜœ\×ÜÚ^™K
[ŠY[[ÜšY\ÊKÛÜœ\×ÜÚ^™JBˆ\ÜÙ\[ŠÚ][VÈšY—H›Üˆ][H[ˆY[[ÜšY\ßJHOHÛÜœ\×ÜÚ^™Bˆ™]\›ˆY[[ÜšY\Ë]Y\šY\Ë]‚‚™Yˆ^ÜØ™[˜ÚX\šÊˆİ]]Ù\ˆİˆ]ˆY[[ÜšY\Îˆ\İÙXİÜİ‹İ—WKˆ]Y\šY\Îˆ\İÙXİÜİ‹İ—WKˆ]ˆ\İÙXİÜİ‹[WWKˆ
‹ˆÙYYˆ[HÑQQŠHOˆ›Û™N‚ˆˆˆ‘^Ü™\›ÙXÚX›H[œ]ÎÈ]™[XZ[œÈHÙ\\˜]Hš[Kˆˆˆ‚ˆİ]]H]
İ]]Ù\ŠBˆİ]]›ZÙ\Š\™[ÏUYK^\İÛÚÏUYJBˆÚ]
İ]]È›Y[[ÜšY\ËšœÛÛ›ŠK›Ü[ŠÈ‹[˜ÛÙ[™ÏH]‹NŠH\È[™N‚ˆ›Üˆ™XÛÜ™[ˆY[[ÜšY\Î‚ˆ[™KÜš]JœÛÛ‹™[\Ê™XÛÜ™[œİ\™WØ\ØÚZOQ˜[ÙJH
È—ˆŠBˆÚ]
İ]]Èœ]Y\šY\ËšœÛÛ›ŠK›Ü[ŠÈ‹[˜ÛÙ[™ÏH]‹NŠH\È[™N‚ˆ›Üˆ™XÛÜ™[ˆ]Y\šY\Î‚ˆ[™KÜš]JœÛÛ‹™[\Ê™XÛÜ™[œİ\™WØ\ØÚZOQ˜[ÙJH
È—ˆŠBˆÚ]
İ]]È]šœÛÛˆŠK›Ü[ŠÈ‹[˜ÛÙ[™ÏH]‹NŠH\È[™N‚ˆœÛÛ‹™[\
ˆÈœÙYYˆÙYY]ˆ]Kˆ[™Kˆ[œİ\™WØ\ØÚZOQ˜[ÙKˆ[™[L‹ˆ
B