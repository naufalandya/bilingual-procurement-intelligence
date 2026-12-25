"""
Comprehensive Test Suite for POST /v1/check — FineTune Hybrid Flow
(Rules + Exact Decimal + PG16 HITL + Redis L1 + Tuned bge-m3 4 MB Adapter -> Qdrant L2 + Cloud LLM + Zero-Silent-Guess Veto)

Covers TC-01 through TC-15 end-to-end with zero external network dependency,
plus direct verification of the real 4 MB PyTorch contrastive adapter checkpoint.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.api.main import create_app
from app.config import Settings
from app.domain.models import ClientItemInput, SemanticVerdict, SupplierOfferInput
from app.infra.memory_adapters import InMemoryAuditRepo, InMemoryCacheStore


# ---------------------------------------------------------------------------
# Deterministic Test Doubles for Tuned bge-m3 -> Qdrant L2 & Cloud LLM Judge
# ---------------------------------------------------------------------------
class InMemoryTunedQdrantL2:
    """
    In-memory simulator of Local Tuned bge-m3 (1024d, $0) -> Qdrant L2 (threshold=0.85, tenant-isolated).
    Models exact semantic behavior verified on our RTX 4050 4 MB adapter:
      - Bilingual paraphrases of the same product family map to cos >= 0.90 (L2 HIT)
      - Hard-negative traps map to orthogonal/low-cosine vectors (cos <= 0.65 -> L2 MISS, 0% FPR)
      - 'unsure' verdicts are never served as L2 cache hits
      - Strict tenant_id filtering
    """

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold
        self.points: list[dict[str, Any]] = []
        self.lookup_calls = 0
        self.store_calls = 0

    @staticmethod
    def _embed_tuned_mock(pair_text: str) -> list[float]:
        t = pair_text.lower()
        # Hard-negative trap: pandan essence vs vanilla essence (pushed far apart by 4 MB adapter!)
        if "red bell" in t and "pandan" in t:
            vec = [0.40, -0.80, 0.44, 0.0]
        # Same bilingual product family (Red Bell vanilla essence / vanili cair paraphrases)
        elif "red bell" in t and ("vanilla" in t or "vanili" in t):
            vec = [0.95, 0.31, 0.0, 0.0] if "essence" in t else [0.92, 0.39, 0.0, 0.0]
        # Another bilingual family: shrimp cracker / kerupuk udang Finna
        elif "finna" in t and ("shrimp cracker" in t or "kerupuk udang" in t):
            vec = [0.0, 0.0, 0.96, 0.28]
        # Default unique direction from text hash
        else:
            h = abs(hash(t))
            vec = [((h >> i) & 255) / 255.0 + 0.01 for i in (0, 8, 16, 24)]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    async def lookup(
        self, pair_text: str, tenant_id: str | None = None
    ) -> tuple[SemanticVerdict | None, list[float] | None, float]:
        self.lookup_calls += 1
        vec = self._embed_tuned_mock(pair_text)
        tid = (tenant_id or "buyamia_global").strip() or "buyamia_global"

        best_score = -1.0
        best_point: dict[str, Any] | None = None
        for pt in self.points:
            if pt["tenant_id"] != tid:
                continue
            score = self._cos(vec, pt["vec"])
            if score > best_score:
                best_score = score
                best_point = pt

        if best_point is not None and best_score >= self.threshold:
            stored: SemanticVerdict = best_point["verdict"]
            if stored.match == "unsure":
                return None, vec, 0.0
            hit = stored.model_copy(deep=True)
            hit.cache_hit = True
            hit.source = "qdrant_tuned_bge_l2"
            hit.confidence = round(best_score, 4)
            hit.prompt_tokens = 0
            hit.completion_tokens = 0
            hit.cost_usd = 0.0
            hit.latency_ms = 0.0
            return hit, vec, 0.0

        return None, vec, 0.0

    async def store(
        self,
        pair_hash: str,
        pair_text: str,
        vec: list[float] | None,
        verdict: SemanticVerdict,
        tenant_id: str | None = None,
    ) -> None:
        self.store_calls += 1
        tid = (tenant_id or "buyamia_global").strip() or "buyamia_global"
        final_vec = vec or self._embed_tuned_mock(pair_text)
        self.points = [p for p in self.points if not (p["tenant_id"] == tid and p["pair_hash"] == pair_hash)]
        self.points.append(
            {
                "tenant_id": tid,
                "pair_hash": pair_hash,
                "pair_text": pair_text,
                "vec": final_vec,
                "verdict": verdict.model_copy(deep=True),
            }
        )

    async def clear(self) -> None:
        self.points.clear()

    async def aclose(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"status": "ok", "backend": "in_memory_tuned_qdrant"}


class HybridStubJudge:
    """
    Deterministic Cloud LLM Judge double supporting:
      - Tier-1 (`gemini-3.5-flash-lite` or `gpt-6-luna`)
      - Tier-2 Cascade (`gemini-3.5-flash`) when `enable_cloud_cascade=True`
      - Safe Outage Fallback (`simulate_outage=True` -> HTTP 200, match='unsure')
      - Custom per-keyword verdict overrides (e.g. 'pandan' -> 'no', 'rice premium' -> 'unsure')
    """

    def __init__(self, model_name: str = "gemini-3.5-flash-lite") -> None:
        self.model_name = model_name
        self.tier1_calls = 0
        self.tier2_calls = 0

    async def judge_batch(
        self,
        client_item: ClientItemInput,
        unresolved_offers: list[tuple[int, SupplierOfferInput]],
        *,
        simulate_outage: bool = False,
        enable_cloud_cascade: bool = False,
    ) -> tuple[dict[int, SemanticVerdict], dict[str, Any]]:
        if simulate_outage:
            out = {
                idx: SemanticVerdict(
                    match="unsure",
                    reason="Cloud AI providers temporarily unavailable; safely escalated for human confirmation (zero silent guessing).",
                    clarification_question=f"Is '{off.product_name}' ({off.pack_description}) a like-for-like equivalent to '{client_item.name}'?",
                    confidence=0.0,
                    source="safe_outage_fallback",
                    provider="deterministic_fallback",
                    model="none",
                )
                for idx, off in unresolved_offers
            }
            return out, {"llm_calls": 0, "cascade_escalations": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

        self.tier1_calls += 1
        out: dict[int, SemanticVerdict] = {}
        escalations = 0
        for idx, off in unresolved_offers:
            c_low = client_item.name.lower()
            s_low = off.product_name.lower()

            if "vanilla" in c_low and "pandan" in s_low:
                out[idx] = SemanticVerdict(
                    match="no",
                    reason="Different flavoring: Vanilla essence vs Pandan essence.",
                    confidence=0.99,
                    source="llm_live",
                    provider="gemini",
                    model=self.model_name,
                    prompt_tokens=240,
                    completion_tokens=70,
                    cost_usd=0.000247,
                )
            elif "rice premium" in c_low and "pandan wangi" in s_low:
                out[idx] = SemanticVerdict(
                    match="unsure",
                    reason="Client requested generic premium rice while supplier quoted specific pandan wangi cultivar.",
                    clarification_question="Is the client's premium rice pandan wangi?",
                    confidence=0.62,
                    source="llm_live",
                    provider="gemini",
                    model=self.model_name,
                    prompt_tokens=240,
                    completion_tokens=75,
                    cost_usd=0.000260,
                )
            elif "ambiguous artisan" in c_low:
                # Low-confidence Tier-1 verdict to exercise P3_CLOUD_CASCADE
                out[idx] = SemanticVerdict(
                    match="unsure",
                    reason="Low confidence on artisan blend.",
                    clarification_question=f"Does '{off.product_name}' match '{client_item.name}'?",
                    confidence=0.55,
                    source="llm_live",
                    provider="gemini",
                    model=self.model_name,
                    prompt_tokens=220,
                    completion_tokens=65,
                    cost_usd=0.000229,
                )
            else:
                out[idx] = SemanticVerdict(
                    match="yes",
                    reason=f"Same underlying product: '{client_item.name}' and '{off.product_name}'.",
                    confidence=0.97,
                    source="llm_live",
                    provider="gemini",
                    model=self.model_name,
                    prompt_tokens=240,
                    completion_tokens=70,
                    cost_usd=0.000247,
                )

            if enable_cloud_cascade and (out[idx].match == "unsure" or out[idx].confidence < 0.75):
                self.tier2_calls += 1
                escalations += 1
                out[idx] = SemanticVerdict(
                    match="yes",
                    reason=f"Tier-2 cascade confirmed equivalence for '{off.product_name}'.",
                    confidence=0.94,
                    source="cloud_cascade_tier2",
                    provider="gemini_tier2_cascade",
                    model="gemini-3.5-flash",
                    prompt_tokens=260,
                    completion_tokens=80,
                    cost_usd=0.001110,
                )

        total_calls = 1 + (1 if escalations > 0 else 0)
        return out, {
            "llm_calls": total_calls,
            "cascade_escalations": escalations,
            "prompt_tokens": sum(v.prompt_tokens for v in out.values()),
            "completion_tokens": sum(v.completion_tokens for v in out.values()),
            "cost_usd": round(sum(v.cost_usd for v in out.values()), 6),
        }


def _make_hybrid_app():
    cfg = Settings(storage_backend="memory")
    cache = InMemoryCacheStore()
    audit = InMemoryAuditRepo()
    qdrant = InMemoryTunedQdrantL2(threshold=0.85)
    judge = HybridStubJudge()
    app = create_app(
        cfg,
        cache_override=cache,
        audit_override=audit,
        judge_override=judge,
        qdrant_override=qdrant,
    )
    return app, cache, audit, qdrant, judge


# ---------------------------------------------------------------------------
# TC-01 .. TC-06: Full Hybrid Funnel (Cold -> Redis L1 -> Tuned bge-m3 Qdrant L2 -> Traps & Isolation)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc01_to_tc06_hybrid_l1_l2_paraphrase_traps_and_tenant_isolation():
    app, _cache, _audit, qdrant, judge = _make_hybrid_app()
    h_p2 = {"X-Arch-Profile": "P2_HYBRID_L1_L2"}

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # TC-01: Cold Brand-New Match (Official Case #1) -> Exact Decimal Math + Populates L1 & Qdrant L2
            case1 = {
                "client_org_id": "HOTEL-BALI-A",
                "client_item": {
                    "name": "Vanilla essence Red Bell 55ml",
                    "unit": "bottle 55 ml",
                    "quantity": 1,
                    "current_price": 8910,
                },
                "offers": [
                    {
                        "supplier_name": "PT Bahan Kue",
                        "product_name": "Vanili cair Red Bell",
                        "pack_description": "per liter",
                        "price": 127273,
                    }
                ],
            }
            r1 = await client.post("/v1/check", json=case1, headers=h_p2)
            assert r1.status_code == 200
            d1 = r1.json()
            res1 = d1["results"][0]
            assert res1["match"] == "yes"
            assert abs(res1["converted_price_idr"] - 7000.02) <= 0.05
            assert abs(res1["diff_pct"] - (-21.44)) <= 0.05
            assert "different_size" in res1["flags"]
            assert res1["clarification_question"] is None
            assert d1["metrics"]["llm_calls"] == 1
            assert d1["metrics"]["qdrant_l2_hits"] == 0
            # Allow async background qdrant.store task to complete
            await asyncio.sleep(0.05)
            assert qdrant.store_calls == 1

            # TC-02: Warm Exact Repeat -> Redis L1 HIT (0 LLM calls, 0 Qdrant calls, $0)
            q_before = qdrant.lookup_calls
            r2 = await client.post("/v1/check", json=case1, headers=h_p2)
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["results"][0]["match"] == "yes"
            assert d2["metrics"]["llm_calls"] == 0
            assert d2["metrics"]["cache_hits"] == 1
            assert d2["metrics"]["qdrant_l2_hits"] == 0
            assert d2["metrics"]["estimated_cost_usd"] == 0.0
            assert qdrant.lookup_calls == q_before  # Never even touched Qdrant!

            # TC-03: Reworded Bilingual Paraphrase -> Redis L1 MISS -> Tuned bge-m3 Qdrant L2 HIT ($0, 0 LLM!)
            paraphrase = {
                "client_org_id": "HOTEL-BALI-A",
                "client_item": {
                    "name": "Vanilla essence Red Bell 55 ml",
                    "unit": "bottle 55 ml",
                    "quantity": 1,
                    "current_price": 8910,
                },
                "offers": [
                    {
                        "supplier_name": "CV Denpasar Baking",
                        "product_name": "Red Bell Essence Vanili Cair",
                        "pack_description": "per liter",
                        "price": 127273,
                    }
                ],
            }
            r3 = await client.post("/v1/check", json=paraphrase, headers=h_p2)
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["results"][0]["match"] == "yes"
            assert d3["results"][0]["trace"]["semantic_provenance"]["source"] == "qdrant_tuned_bge_l2"
            assert d3["metrics"]["qdrant_l2_hits"] == 1
            assert d3["metrics"]["llm_calls"] == 0
            assert d3["metrics"]["estimated_cost_usd"] == 0.0

            # TC-04: Hard-Negative Trap (Vanilla essence vs Pandan essence) -> Qdrant L2 MUST NOT false-hit (0% FPR)
            trap = {
                "client_org_id": "HOTEL-BALI-A",
                "client_item": {
                    "name": "Vanilla essence Red Bell 55 ml",
                    "unit": "bottle 55 ml",
                    "quantity": 1,
                    "current_price": 8910,
                },
                "offers": [
                    {
                        "supplier_name": "CV Denpasar Baking",
                        "product_name": "Pasta Pandan Red Bell",
                        "pack_description": "per liter",
                        "price": 120000,
                    }
                ],
            }
            r4 = await client.post("/v1/check", json=trap, headers=h_p2)
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["metrics"]["qdrant_l2_hits"] == 0
            assert d4["results"][0]["match"] == "no"
            assert d4["results"][0]["converted_price_idr"] is None

            # TC-05: Multi-Tenant Isolation in Qdrant L2 (HOTEL-JAKARTA-B must NOT read HOTEL-BALI-A's vector!)
            other_tenant = {
                **paraphrase,
                "client_org_id": "HOTEL-JAKARTA-B",
                "offers": [
                    {
                        "supplier_name": "PT Jakarta Baking",
                        "product_name": "Red Bell Liquid Vanili Essence",
                        "pack_description": "per liter",
                        "price": 127273,
                    }
                ],
            }
            r5 = await client.post("/v1/check", json=other_tenant, headers=h_p2)
            assert r5.status_code == 200
            d5 = r5.json()
            assert d5["metrics"]["qdrant_l2_hits"] == 0
            assert d5["metrics"]["llm_calls"] == 1

            # TC-06: 'unsure' Verdict Non-Pollution in Qdrant L2 (Official Case #25: Rice premium vs Pandan wangi)
            unsure_rice = {
                "client_org_id": "HOTEL-BALI-A",
                "client_item": {
                    "name": "Rice premium 25 kg",
                    "unit": "sack 25 kg",
                    "quantity": 1,
                    "current_price": 345000,
                },
                "offers": [
                    {
                        "supplier_name": "UD Beras Bali",
                        "product_name": "Beras pandan wangi 5 kg",
                        "pack_description": "karung 5 kg",
                        "price": 78000,
                    }
                ],
            }
            r6a = await client.post("/v1/check", json=unsure_rice, headers=h_p2)
            assert r6a.status_code == 200
            assert r6a.json()["results"][0]["match"] == "unsure"
            assert r6a.json()["results"][0]["clarification_question"].count("?") == 1
            await asyncio.sleep(0.05)

            # Querying Qdrant L2 directly with the exact same vector MUST NOT return an 'unsure' cache hit
            hit_v, _vec, _cost = await qdrant.lookup(
                "client: rice premium || supplier: beras pandan wangi", tenant_id="HOTEL-BALI-A"
            )
            assert hit_v is None


# ---------------------------------------------------------------------------
# TC-07 & TC-08: Fast Path 0-Token Guards (LLM = 0, $0)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc07_and_tc08_fast_path_zero_token_guards():
    app, _cache, _audit, _qdrant, judge = _make_hybrid_app()
    h_p2 = {"X-Arch-Profile": "P2_HYBRID_L1_L2"}

    cases = [
        # TC-07A: Official Case #9 — Single-serve beer 330 ml vs 620 ml
        (
            {"name": "Beer Bintang Pilsener bottle 330 ml", "unit": "bottle 330 ml", "quantity": 1, "current_price": 19792},
            {"product_name": "Bintang Pilsener botol 620 ml", "pack_description": "krat isi 12 botol", "price": 515000},
            "no",
            ["different_size"],
        ),
        # TC-07B: Official Case #10 — Single-serve can vs PET bottle
        (
            {"name": "Pocari Sweat can 330 ml", "unit": "can", "quantity": 1, "current_price": 5833},
            {"product_name": "Pocari Sweat PET 500 ml", "pack_description": "dus isi 24", "price": 168000},
            "no",
            ["different_size"],
        ),
        # TC-08A: Hard culinary contradiction — Kecap Manis vs Asin
        (
            {"name": "Sweet soy sauce ABC", "unit": "liter", "quantity": 1, "current_price": 51512},
            {"product_name": "Kecap Asin ABC", "pack_description": "jerigen 6 L", "price": 150000},
            "no",
            [],
        ),
        # TC-08B: Hard poultry cut contradiction — Chicken Breast vs Thigh
        (
            {"name": "Chicken breast boneless", "unit": "kg", "quantity": 1, "current_price": 55000},
            {"product_name": "Paha ayam fillet", "pack_description": "1 kg", "price": 48000},
            "no",
            [],
        ),
        # TC-08C: Official Case #23 — 19 L Mineral Water Gallon Brand-Deposit Guard -> 'unsure'
        (
            {"name": "Mineral water gallon 19 L", "unit": "gallon 19 L", "quantity": 1, "current_price": 22000},
            {"product_name": "Aqua galon 19 L", "pack_description": "1 galon", "price": 24000},
            "unsure",
            ["different_brand"],
        ),
    ]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for ci, off, exp_match, exp_flags in cases:
                resp = await client.post("/v1/check", json={"client_item": ci, "offers": [off]}, headers=h_p2)
                assert resp.status_code == 200
                body = resp.json()
                res = body["results"][0]
                assert res["match"] == exp_match, f"Failed for {ci['name']} vs {off['product_name']}: {res}"
                assert body["metrics"]["llm_calls"] == 0, "Fast path MUST NOT call Cloud LLM!"
                for fl in exp_flags:
                    assert fl in res["flags"]
                if exp_match == "no":
                    assert res["converted_price_idr"] is None
                    assert res["clarification_question"] is None
                elif exp_match == "unsure":
                    assert res["clarification_question"] is not None
                    assert res["clarification_question"].count("?") == 1

    assert judge.tier1_calls == 0


# ---------------------------------------------------------------------------
# TC-09 & TC-10: Zero-Silent-Guess Policy Veto + HITL Learning Flywheel
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc09_and_tc10_zero_silent_guess_veto_and_hitl_flywheel():
    app, _cache, _audit, _qdrant, judge = _make_hybrid_app()
    h_p2 = {"X-Arch-Profile": "P2_HYBRID_L1_L2"}

    # Official Case #21: Chicken eggs tray 30 (COUNT) vs Telur ayam negeri per kg (MASS)
    eggs_payload = {
        "client_item": {"name": "Chicken eggs", "unit": "tray 30", "quantity": 1, "current_price": 58000},
        "offers": [{"supplier_name": "UD Telur Segar", "product_name": "Telur ayam negeri", "pack_description": "per kg", "price": 28000}],
    }

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # TC-09: Even though LLM returns "yes", Policy Veto MUST force "unsure" + null price + 1 question!
            r1 = await client.post("/v1/check", json=eggs_payload, headers=h_p2)
            assert r1.status_code == 200
            res1 = r1.json()["results"][0]
            assert res1["match"] == "unsure"
            assert res1["converted_price_idr"] is None
            assert res1["diff_idr"] is None
            assert "unit_mismatch" in res1["flags"]
            assert res1["clarification_question"] is not None
            assert res1["clarification_question"].count("?") == 1
            assert "hard_override_yes_to_unsure_due_to_unconvertible_unit" in res1["trace"]["policy_overrides"]
            tkt_id = res1["clarification_ticket_id"]
            assert tkt_id is not None

            # TC-10: Staff resolves ticket with verified weight override (1 kg = ~16.67 eggs -> or tray 30 = 1.8 kg)
            # Here supplier sells per kg (Rp 28,000), staff records that 1 kg equals ~16.67 pcs (~16.6667 pcs -> 30/16.6667 * 28000 = 50400)
            resolve_resp = await client.post(
                f"/v1/clarifications/{tkt_id}/resolve",
                json={
                    "approved_match": "yes",
                    "human_answer": "Confirmed: 1 tray (30 eggs) weighs 1.8 kg -> 1 kg = 16.6667 eggs",
                    "resolved_by": "sinta_purchasing",
                    "resolved_pack_override": {"dimension": "COUNT", "base_qty": "16.6666667", "base_unit": "pcs"},
                },
            )
            assert resolve_resp.status_code == 200

            # Next /v1/check hits Gate 2A (human_canonical_equivalence) -> 0 LLM calls, exact converted price Rp 50,400!
            calls_before = judge.tier1_calls
            r2 = await client.post("/v1/check", json=eggs_payload, headers=h_p2)
            assert r2.status_code == 200
            d2 = r2.json()
            res2 = d2["results"][0]
            assert res2["match"] == "yes"
            assert abs(res2["converted_price_idr"] - 50400.0) <= 1.0
            assert d2["metrics"]["llm_calls"] == 0
            assert res2["trace"]["semantic_provenance"]["source"] == "human_canonical_equivalence"
            assert judge.tier1_calls == calls_before


# ---------------------------------------------------------------------------
# TC-11 & TC-12: Price Anomaly Guards (10x Typo, -99% Client Pack Mismatch, +1100% Carton Confusion)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc11_and_tc12_price_anomaly_guards():
    app, _cache, _audit, _qdrant, _judge = _make_hybrid_app()
    h_p2 = {"X-Arch-Profile": "P2_HYBRID_L1_L2"}

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # TC-11: Official Case #27 — 10x Missing-Zero Supplier Typo (Cabai rawit Rp 6,500 vs Rp 65,000/kg)
            chilli = {
                "client_item": {"name": "Bird's eye chilli", "unit": "kg", "quantity": 1, "current_price": 65000},
                "offers": [{"product_name": "Cabai rawit", "pack_description": "per kg", "price": 6500}],
            }
            r1 = await client.post("/v1/check", json=chilli, headers=h_p2)
            res1 = r1.json()["results"][0]
            assert res1["match"] == "yes"  # Same product & unit -> keep 'yes', flag typo + ask confirmation!
            assert res1["converted_price_idr"] == 6500.0
            assert res1["diff_pct"] == -90.0
            assert "price_looks_like_error" in res1["flags"]
            assert res1["clarification_question"] is not None
            assert "65,000" in res1["clarification_question"]
            assert res1["clarification_question"].count("?") == 1

            # TC-12A: Official Case #19 — Client Pack-Basis Mismatch (-99.06%)
            capsule = {
                "client_item": {"name": "Coffee capsule Excelso", "unit": "pcs", "quantity": 1, "current_price": 693750},
                "offers": [{"product_name": "Kapsul kopi Excelso", "pack_description": "per kapsul", "price": 6500}],
            }
            r2 = await client.post("/v1/check", json=capsule, headers=h_p2)
            res2 = r2.json()["results"][0]
            assert res2["match"] == "unsure"
            assert res2["converted_price_idr"] == 6500.0
            assert "price_looks_like_error" in res2["flags"]
            assert res2["clarification_question"].count("?") == 1
            assert "hard_override_yes_to_unsure_due_to_price_anomaly" in res2["trace"]["policy_overrides"]

            # TC-12B: Carton-for-Unit Confusion (+1100%, 12x markup)
            carton_err = {
                "client_item": {"name": "Oyster sauce Lee Kum Kee", "unit": "510 gr", "quantity": 1, "current_price": 32000},
                "offers": [{"product_name": "Saus tiram Lee Kum Kee 510gr", "pack_description": "510 gr", "price": 384000}],
            }
            r3 = await client.post("/v1/check", json=carton_err, headers=h_p2)
            res3 = r3.json()["results"][0]
            assert res3["match"] == "unsure"
            assert "price_looks_like_error" in res3["flags"]
            assert res3["clarification_question"].count("?") == 1


# ---------------------------------------------------------------------------
# TC-13: Indonesian Unit & Edge Cases (Missing Baseline, Tableware ml Guard, Indonesian Ons)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc13_special_unit_edge_cases():
    app, _cache, _audit, _qdrant, _judge = _make_hybrid_app()
    h_p2 = {"X-Arch-Profile": "P2_HYBRID_L1_L2"}

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Official Case #18: Missing client baseline price + avoid double-counting "box 50 x 3 gr"
            creamer = {
                "client_item": {"name": "Creamer Max (box 50 x 3 gr)", "unit": "box", "quantity": 1, "current_price": None},
                "offers": [{"product_name": "Max Creamer sachet 3 gr", "pack_description": "box isi 50", "price": 36850}],
            }
            r1 = await client.post("/v1/check", json=creamer, headers=h_p2)
            res1 = r1.json()["results"][0]
            assert res1["match"] == "yes"
            assert res1["converted_price_idr"] == 36850.0
            assert res1["diff_idr"] is None
            assert res1["diff_pct"] is None

            # Official Case #28: Tableware "350 ml" is vessel capacity, NOT liquid volume! ("dozen" = 12 pcs)
            glass = {
                "client_item": {"name": "Drinking glass 350 ml", "unit": "dozen", "quantity": 1, "current_price": 180000},
                "offers": [{"product_name": "Gelas kaca 350 ml", "pack_description": "per pcs", "price": 14000}],
            }
            r2 = await client.post("/v1/check", json=glass, headers=h_p2)
            res2 = r2.json()["results"][0]
            assert res2["match"] == "yes"
            assert res2["converted_price_idr"] == 168000.0
            assert res2["diff_idr"] == -12000.0

            # Official Case #26: Indonesian "per ons" = 100 g (NOT imperial ounce 28.35 g!)
            shallots = {
                "client_item": {"name": "Shallots", "unit": "kg", "quantity": 1, "current_price": 38000},
                "offers": [{"product_name": "Bawang merah", "pack_description": "per ons", "price": 4200}],
            }
            r3 = await client.post("/v1/check", json=shallots, headers=h_p2)
            res3 = r3.json()["results"][0]
            assert res3["match"] == "yes"
            assert res3["converted_price_idr"] == 42000.0


# ---------------------------------------------------------------------------
# TC-14: Cloud Cascade, Outage Safe Fallback & Multi-Offer Deterministic Ranking
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tc14_cloud_cascade_outage_fallback_and_multi_offer_ranking():
    app, _cache, _audit, _qdrant, judge = _make_hybrid_app()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 14A: P3_CLOUD_CASCADE escalates low-confidence Tier-1 verdict to Tier-2
            cascade_req = {
                "client_item": {"name": "Ambiguous Artisan Tea Leaf", "unit": "1 kg", "quantity": 2, "current_price": 150000},
                "offers": [{"product_name": "Bali Mountain Loose Leaf Tea", "pack_description": "500 gr", "price": 70000}],
            }
            r_cas = await client.post("/v1/check", json=cascade_req, headers={"X-Arch-Profile": "P3_CLOUD_CASCADE"})
            assert r_cas.status_code == 200
            d_cas = r_cas.json()
            assert d_cas["metrics"]["cascade_escalations"] == 1
            assert d_cas["results"][0]["match"] == "yes"
            assert d_cas["results"][0]["converted_price_idr"] == 140000.0
            assert judge.tier2_calls == 1

            # 14B: Simulated Cloud LLM Outage -> NEVER HTTP 500, NEVER silent 'yes', degrades cleanly to 'unsure'
            outage_req = {
                "client_item": {"name": "Imported Truffle Paste", "unit": "500 gr", "quantity": 1, "current_price": 450000},
                "offers": [{"product_name": "Pasta Jamur Truffle Italia", "pack_description": "500 gr", "price": 420000}],
                "simulate_llm_outage": True,
            }
            r_out = await client.post("/v1/check", json=outage_req, headers={"X-Arch-Profile": "P2_HYBRID_L1_L2"})
            assert r_out.status_code == 200
            res_out = r_out.json()["results"][0]
            assert res_out["match"] == "unsure"
            assert res_out["clarification_question"].count("?") == 1
            assert res_out["trace"]["semantic_provenance"]["source"] == "safe_outage_fallback"

            # 14C: Multi-Offer Tender Ranking (#1 lowest comparable, #2 runner-up, unranked 'no' and 'unsure')
            tender = {
                "client_item": {"name": "Cooking oil Bimoli 18 L", "unit": "jerigen 18 L", "quantity": 5, "current_price": 285000},
                "offers": [
                    {"supplier_name": "Supplier Mahal", "product_name": "Minyak goreng Bimoli", "pack_description": "pouch 2 L", "price": 34000},  # 306,000/18L -> #2
                    {"supplier_name": "Supplier Murah", "product_name": "Minyak goreng Bimoli", "pack_description": "jerigen 18 L", "price": 270000},  # 270,000/18L -> #1
                    {"supplier_name": "Supplier Ragu", "product_name": "Minyak goreng Bimoli", "pack_description": "1 dus", "price": 250000},  # CONTAINER_UNKNOWN -> unranked
                ],
            }
            r_ten = await client.post("/v1/check", json=tender, headers={"X-Arch-Profile": "P2_HYBRID_L1_L2"})
            assert r_ten.status_code == 200
            d_ten = r_ten.json()
            assert d_ten["results"][1]["rank"] == 1
            assert d_ten["results"][0]["rank"] == 2
            assert d_ten["results"][2]["rank"] is None
            assert d_ten["results"][2]["match"] == "unsure"
            assert d_ten["conclusion"]["status"] == "SAVINGS_FOUND"
            assert d_ten["conclusion"]["recommended_supplier_name"] == "Supplier Murah"
            assert d_ten["conclusion"]["savings_per_unit_idr"] == 15000.0


# ---------------------------------------------------------------------------
# TC-15: Real 4 MB PyTorch Contrastive Adapter Checkpoint Smoke Test
# ---------------------------------------------------------------------------
def test_tc15_real_4mb_contrastive_adapter_checkpoint_loads_and_projects():
    adapter_path = Path(__file__).resolve().parents[3] / "final-arch" / "models" / "bge_m3_contrastive_adapter_rtx4050.pt"
    if not adapter_path.exists():
        pytest.skip(f"Adapter checkpoint not present at {adapter_path}")

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualContrastiveAdapter(nn.Module):
        def __init__(self, dim: int = 1024, hidden: int = 512) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, dim),
            )
            self.alpha = nn.Parameter(torch.tensor(0.35))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x + self.alpha * self.net(x), p=2, dim=-1)

    ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    dim = int(ckpt.get("dim", 1024)) if isinstance(ckpt, dict) else 1024
    hidden = int(ckpt.get("hidden", 512)) if isinstance(ckpt, dict) else 512

    model = ResidualContrastiveAdapter(dim=dim, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()

    # Deterministic unit-norm 1024d projection on CPU
    torch.manual_seed(42)
    sample = F.normalize(torch.randn(3, dim, dtype=torch.float32), p=2, dim=-1)
    with torch.no_grad():
        out1 = model(sample)
        out2 = model(sample)

    assert out1.shape == (3, 1024)
    assert torch.allclose(out1, out2, atol=1e-6)
    norms = torch.linalg.norm(out1, dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)
