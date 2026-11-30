"""PACE: Provenance & Data Lineage Ledger.

Maintains an immutable, traceable record of provenance for all canonical records,
documenting source origin, raw source identifiers, timestamps, transformations,
and reconciliation outcomes.

Ensures:
1. Idempotent ingestion (re-running never duplicates canonical records).
2. Complete audit trail from raw API payload to simulation-ready feature.
3. Explicit traceability of winning source in cross-source reconciliations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.schemas import DATA_LINEAGE_SCHEMA
from src.data.storage import DEFAULT_BASE_DIR, load_parquet, save_parquet
from src.data.unified_contracts import DataLineageRecord

logger = logging.getLogger(__name__)


class DataLineageTracker:
    """Manages recording, querying, and persisting provenance audit records."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or DEFAULT_BASE_DIR
        self._ledger: Dict[str, DataLineageRecord] = {}
        self._lineage_file = self.base_dir / "data" / "historical" / "data_lineage.parquet"
        self._load_existing_ledger()

    def _load_existing_ledger(self) -> None:
        """Load persisted lineage records from disk if present."""
        if self._lineage_file.exists():
            try:
                table = pq.read_table(self._lineage_file)
                df = table.to_pandas()
                for row in df.to_dict("records"):
                    rec = DataLineageRecord(
                        canonical_record_id=str(row.get("canonical_record_id", "")),
                        domain=str(row.get("domain", "")),
                        canonical_event_id=str(row.get("canonical_event_id", "")),
                        source_api=str(row.get("source_api", "")),
                        source_record_id=str(row.get("source_record_id", "")),
                        ingestion_timestamp=str(row.get("ingestion_timestamp", "")),
                        transformation_pipeline=str(row.get("transformation_pipeline", "")),
                        reconciliation_outcome=str(row.get("reconciliation_outcome", "")),
                        selected_source=str(row.get("selected_source", "")),
                        selection_reason=str(row.get("selection_reason", "")),
                        pipeline_version=str(row.get("pipeline_version", "PACE-1.0-Stage5.6")),
                    )
                    self._ledger[rec.canonical_record_id] = rec
                logger.debug(f"Loaded {len(self._ledger)} lineage records from disk.")
            except Exception as e:
                logger.warning(f"Could not load lineage ledger: {e}")

    def record_lineage(
        self,
        canonical_record_id: str,
        domain: str,
        canonical_event_id: str,
        source_api: str,
        source_record_id: str = "",
        transformation_pipeline: str = "canonical_normalization",
        reconciliation_outcome: str = "STANDALONE",
        selected_source: Optional[str] = None,
        selection_reason: str = "Authoritative ingestion",
        ingestion_timestamp: Optional[str] = None,
    ) -> DataLineageRecord:
        """Record or update provenance lineage for a canonical record."""
        now = ingestion_timestamp or datetime.now(timezone.utc).isoformat()
        winning_source = selected_source or source_api

        record = DataLineageRecord(
            canonical_record_id=canonical_record_id,
            domain=domain,
            canonical_event_id=canonical_event_id,
            source_api=source_api,
            source_record_id=str(source_record_id),
            ingestion_timestamp=now,
            transformation_pipeline=transformation_pipeline,
            reconciliation_outcome=reconciliation_outcome,
            selected_source=winning_source,
            selection_reason=selection_reason,
        )
        self._ledger[canonical_record_id] = record
        return record

    def get_lineage(self, canonical_record_id: str) -> Optional[DataLineageRecord]:
        """Retrieve lineage record for a canonical entity or result."""
        return self._ledger.get(canonical_record_id)

    def list_lineage(
        self,
        domain: Optional[str] = None,
        source_api: Optional[str] = None,
        limit: int = 100,
    ) -> List[DataLineageRecord]:
        """List lineage records filtered by domain or source."""
        records = list(self._ledger.values())
        if domain:
            records = [r for r in records if r.domain == domain]
        if source_api:
            records = [r for r in records if source_api.lower() in r.source_api.lower()]
        return records[:limit]

    def save_ledger(self) -> Path:
        """Persist lineage ledger to Parquet idempotently."""
        if not self._ledger:
            logger.debug("Lineage ledger is empty; skipping write.")
            return self._lineage_file

        records_data = [r.to_dict() for r in self._ledger.values()]
        df = pd.DataFrame(records_data, columns=DATA_LINEAGE_SCHEMA.names)
        self._lineage_file.parent.mkdir(parents=True, exist_ok=True)
        save_parquet(df, self._lineage_file, schema=DATA_LINEAGE_SCHEMA)
        logger.info(f"Persisted {len(df)} lineage records to {self._lineage_file}")
        return self._lineage_file

    def get_provenance_summary(self) -> Dict[str, Any]:
        """Return aggregate statistics on source contributions and reconciliation outcomes."""
        source_counts: Dict[str, int] = {}
        domain_counts: Dict[str, int] = {}
        outcome_counts: Dict[str, int] = {}

        for r in self._ledger.values():
            source_counts[r.source_api] = source_counts.get(r.source_api, 0) + 1
            domain_counts[r.domain] = domain_counts.get(r.domain, 0) + 1
            outcome_counts[r.reconciliation_outcome] = outcome_counts.get(r.reconciliation_outcome, 0) + 1

        return {
            "total_records": len(self._ledger),
            "sources": source_counts,
            "domains": domain_counts,
            "outcomes": outcome_counts,
        }

    def record_lineage_batch(self, records: List[DataLineageRecord]) -> int:
        """Idempotently record a batch of DataLineageRecord entries into the ledger."""
        for rec in records:
            self._ledger[rec.canonical_record_id] = rec
        return len(records)

    @staticmethod
    def _classify_provider(source_api_val: str, rel_path: str) -> str:
        """Map a source_api string or file path to one of the five canonical providers."""
        s = (source_api_val or "").lower()
        p = rel_path.lower()
        if "jolpica" in s or p.startswith("jolpica/"):
            return "jolpica"
        if "fastf1" in s:
            return "fastf1"
        if "kaggle" in s:
            return "kaggle"
        if "openf1" in s or p.startswith("openf1/"):
            return "openf1"
        if "tum" in s or p.startswith("tum/"):
            return "tum"
        return "other"

    def audit_five_source_provenance(self) -> Dict[str, Dict[str, Any]]:
        """Audit actual datasets and records ingested vs lineage ledger coverage across all 5 providers."""
        providers = ["fastf1", "kaggle", "jolpica", "openf1", "tum"]
        audit: Dict[str, Dict[str, Any]] = {
            p: {
                "datasets_ingested": [],
                "records_ingested": 0,
                "records_with_inline_provenance": 0,
                "records_with_lineage_ledger": 0,
                "records_without_lineage_ledger": 0,
                "source_identifiers_retained": set(),
                "transformations_recorded": set(),
                "reconciliation_outcomes": {},
            }
            for p in providers
        }

        hist_dir = self.base_dir / "data" / "historical"
        skip_files = {
            "data_lineage.parquet",
            "data_quality_scorecard.parquet",
            "cross_source_discrepancies.parquet",
            "unified_events.parquet",
            "unified_sessions.parquet",
        }

        if hist_dir.exists():
            for pf in sorted(hist_dir.rglob("*.parquet")):
                rel = str(pf.relative_to(hist_dir))
                if rel in skip_files:
                    continue
                try:
                    table = pq.read_table(pf)
                    cols = table.column_names
                    n_rows = table.num_rows
                    has_inline = ("source_api" in cols and "retrieved_at" in cols) or (
                        rel == "tum/tum_circuits_summary.parquet" and "source_commit" in cols and "retrieved_at" in cols
                    )
                    if "source_api" in cols:
                        vc = table.column("source_api").to_pandas().value_counts(dropna=False).to_dict()
                        for src_val, cnt in vc.items():
                            prov = self._classify_provider(str(src_val), rel)
                            if prov in audit:
                                if rel not in audit[prov]["datasets_ingested"]:
                                    audit[prov]["datasets_ingested"].append(rel)
                                audit[prov]["records_ingested"] += int(cnt)
                                if has_inline:
                                    audit[prov]["records_with_inline_provenance"] += int(cnt)
                                audit[prov]["source_identifiers_retained"].add(str(src_val))
                    elif rel.startswith("tum/"):
                        prov = "tum"
                        if rel not in audit[prov]["datasets_ingested"]:
                            audit[prov]["datasets_ingested"].append(rel)
                        audit[prov]["records_ingested"] += int(n_rows)
                        if has_inline:
                            audit[prov]["records_with_inline_provenance"] += int(n_rows)
                        audit[prov]["source_identifiers_retained"].add("tum.ftm (source_commit)")
                except Exception as e:
                    logger.warning(f"Failed auditing {rel}: {e}")

        # Count lineage ledger entries per provider
        for rec in self._ledger.values():
            prov = self._classify_provider(rec.source_api, rec.domain)
            if prov in audit:
                audit[prov]["records_with_lineage_ledger"] += 1
                audit[prov]["transformations_recorded"].add(rec.transformation_pipeline)
                outc = rec.reconciliation_outcome
                audit[prov]["reconciliation_outcomes"][outc] = (
                    audit[prov]["reconciliation_outcomes"].get(outc, 0) + 1
                )

        # Compute missing counts & convert sets to sorted lists
        for prov, d in audit.items():
            d["records_without_lineage_ledger"] = max(
                0, d["records_ingested"] - d["records_with_lineage_ledger"]
            )
            d["source_identifiers_retained"] = sorted(list(d["source_identifiers_retained"]))
            d["transformations_recorded"] = sorted(list(d["transformations_recorded"]))

        return audit

    def detect_missing_lineage(self) -> Dict[str, int]:
        """Return count of ingested records lacking a corresponding lineage ledger entry per provider."""
        audit = self.audit_five_source_provenance()
        return {prov: info["records_without_lineage_ledger"] for prov, info in audit.items()}
