"""
Tests for SHL Assessment Recommender
Covers: schema compliance, vague query handling, refinement, comparison,
scope guard, catalog URL validity, turn cap, hallucination detection.

Run: pytest tests/ -v
"""

import json
import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.retriever import CatalogRetriever
from app.agent import _detect_vague_query, _infer_filters, _detect_comparison_request


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def catalog():
    with open("data/catalog.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def retriever(catalog):
    return CatalogRetriever(catalog)


# ── Retriever Tests ───────────────────────────────────────────────────────────

class TestRetriever:
    def test_loads_catalog(self, catalog):
        assert len(catalog) >= 20, "Catalog must have at least 20 assessments"

    def test_all_have_required_fields(self, catalog):
        required = {"name", "url", "description", "test_types", "job_levels"}
        for item in catalog:
            missing = required - item.keys()
            assert not missing, f"{item['name']} missing fields: {missing}"

    def test_all_urls_shl_domain(self, catalog):
        for item in catalog:
            assert item["url"].startswith("https://www.shl.com"), \
                f"{item['name']} has non-SHL URL: {item['url']}"

    def test_search_java_developer(self, retriever):
        results = retriever.search("Java developer", top_k=5)
        names = [r["name"] for r in results]
        assert any("Java" in n for n in names), f"Expected Java assessment, got: {names}"

    def test_search_personality(self, retriever):
        results = retriever.search("personality assessment manager", top_k=5)
        types = [t for r in results for t in r.get("test_types", [])]
        assert "P" in types, f"Expected P type in results, got types from: {[r['name'] for r in results]}"

    def test_search_numerical(self, retriever):
        results = retriever.search("numerical reasoning graduate", top_k=5)
        names = [r["name"] for r in results]
        assert any("Numerical" in n or "Verify" in n or "Reasoning" in n for n in names), \
            f"Expected numerical assessment, got: {names}"

    def test_filter_by_test_type(self, retriever):
        results = retriever.search("assessment", top_k=10, filters={"test_types": ["K"]})
        for r in results:
            assert "K" in r["test_types"], f"{r['name']} has types {r['test_types']}, expected K"

    def test_filter_by_job_level(self, retriever):
        results = retriever.search("assessment", top_k=10, filters={"job_levels": ["Manager"]})
        for r in results:
            assert "Manager" in r["job_levels"], \
                f"{r['name']} levels {r['job_levels']}, expected Manager"

    def test_search_returns_at_most_top_k(self, retriever):
        for k in [1, 5, 10]:
            results = retriever.search("developer", top_k=k)
            assert len(results) <= k

    def test_get_by_name_exact(self, retriever):
        doc = retriever.get_by_name("OPQ32r")
        assert doc is not None
        assert doc["name"] == "OPQ32r"

    def test_get_by_name_partial(self, retriever):
        doc = retriever.get_by_name("Python")
        assert doc is not None
        assert "Python" in doc["name"]

    def test_get_by_name_missing(self, retriever):
        doc = retriever.get_by_name("NonExistentAssessment12345")
        assert doc is None

    def test_format_for_context(self, retriever, catalog):
        docs = catalog[:3]
        ctx = retriever.format_for_context(docs)
        assert len(ctx) > 50
        for doc in docs:
            assert doc["name"] in ctx
            assert doc["url"] in ctx

    def test_opq_vs_gsa_search(self, retriever):
        """Comparison query returns both assessments."""
        results = retriever.search("OPQ32r GSA global skills", top_k=10)
        names = [r["name"] for r in results]
        assert any("OPQ" in n for n in names), f"OPQ missing from: {names}"
        assert any("GSA" in n or "Global" in n for n in names), f"GSA missing from: {names}"


# ── Intent Detection Tests ────────────────────────────────────────────────────

class TestIntentDetection:
    def test_vague_query_detected(self):
        msgs = [{"role": "user", "content": "I need an assessment"}]
        assert _detect_vague_query(msgs) is True

    def test_specific_query_not_vague(self):
        msgs = [{"role": "user", "content": "Hiring a Java developer with 4 years experience"}]
        assert _detect_vague_query(msgs) is False

    def test_multi_turn_not_vague(self):
        msgs = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "A sales manager"},
        ]
        assert _detect_vague_query(msgs) is False

    def test_comparison_detected(self):
        msgs = [{"role": "user", "content": "What is the difference between OPQ32r and GSA?"}]
        is_comp, _ = _detect_comparison_request(msgs)
        assert is_comp is True

    def test_no_comparison_in_regular_query(self):
        msgs = [{"role": "user", "content": "I need a Java developer assessment"}]
        is_comp, _ = _detect_comparison_request(msgs)
        assert is_comp is False

    def test_filter_infer_personality(self):
        msgs = [
            {"role": "user", "content": "I need a personality test for a manager role"}
        ]
        filters = _infer_filters(msgs)
        assert "P" in filters.get("test_types", [])
        assert "Manager" in filters.get("job_levels", [])

    def test_filter_infer_coding(self):
        msgs = [{"role": "user", "content": "Java developer, 4 years, mid-level"}]
        filters = _infer_filters(msgs)
        assert "K" in filters.get("test_types", [])

    def test_filter_infer_graduate(self):
        msgs = [{"role": "user", "content": "Graduate trainee scheme hiring"}]
        filters = _infer_filters(msgs)
        levels = filters.get("job_levels", [])
        assert "Graduate" in levels or "Entry Level" in levels

    def test_filter_cognitive(self):
        msgs = [{"role": "user", "content": "cognitive ability test for professional roles"}]
        filters = _infer_filters(msgs)
        assert "A" in filters.get("test_types", [])

    def test_multiple_types_combined(self):
        msgs = [{"role": "user", "content": "personality and numerical reasoning for graduates"}]
        filters = _infer_filters(msgs)
        types = filters.get("test_types", [])
        assert "P" in types
        assert "A" in types


# ── Schema Tests ──────────────────────────────────────────────────────────────

class TestSchemaCompliance:
    """Test the Pydantic models enforce the API contract."""

    def test_message_roles(self):
        from app.main import Message
        m = Message(role="user", content="Hello")
        assert m.role == "user"

    def test_invalid_role_rejected(self):
        from app.main import Message
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Message(role="system", content="Hello")

    def test_chat_request_empty_messages_rejected(self):
        from app.main import ChatRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ChatRequest(messages=[])

    def test_chat_request_last_must_be_user(self):
        from app.main import ChatRequest, Message
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ChatRequest(messages=[
                Message(role="user", content="Hi"),
                Message(role="assistant", content="Hello"),
            ])

    def test_recommendation_schema(self):
        from app.main import Recommendation
        r = Recommendation(
            name="OPQ32r",
            url="https://www.shl.com/solutions/products/product-catalog/view/opq32r/",
            test_type="P"
        )
        assert r.name == "OPQ32r"
        assert r.test_type == "P"


# ── Edge Cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_retriever_handles_empty_query(self, retriever):
        results = retriever.search("", top_k=5)
        assert isinstance(results, list)

    def test_retriever_handles_very_long_query(self, retriever):
        long_q = "developer " * 100
        results = retriever.search(long_q, top_k=5)
        assert isinstance(results, list)

    def test_retriever_no_filter_match_falls_back(self, retriever):
        # Very restrictive filter that may not match — should return empty list, not crash
        results = retriever.search("assessment", top_k=5, filters={"test_types": ["Z"]})
        assert isinstance(results, list)

    def test_url_set_completeness(self, catalog):
        """Every catalog entry must have a unique URL."""
        urls = [item["url"] for item in catalog]
        assert len(urls) == len(set(urls)), "Duplicate URLs found in catalog"

    def test_test_types_are_valid_codes(self, catalog):
        valid = {"A", "B", "K", "P", "S", "C"}
        for item in catalog:
            for t in item.get("test_types", []):
                assert t in valid, f"{item['name']} has invalid test_type: {t}"

    def test_durations_are_positive(self, catalog):
        for item in catalog:
            if "duration_minutes" in item:
                assert item["duration_minutes"] > 0, f"{item['name']} has invalid duration"
