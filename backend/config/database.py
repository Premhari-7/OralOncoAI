import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError


MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "oral_cancer_db")
MONGO_COLLECTION = os.environ.get("MONGO_COLLECTION", "predictions")
LOCAL_HISTORY_PATH = Path(
    os.environ.get("LOCAL_HISTORY_PATH", str(Path(__file__).resolve().parent / "local_history.json"))
)


def normalize_patient_id(raw: Any) -> str:
    """Canonicalize Patient ID (e.g. 'pt -01', 'pt-1', 'PT-01' -> 'PT-01')."""
    text = re.sub(r"\s*-\s*", "-", str(raw or "").strip())
    text = re.sub(r"\s+", "-", text).upper()
    if not text:
        return "PT-ANON"
    m = re.match(r"^PT[-_ ]?(\d+)$", text)
    if m:
        num = int(m.group(1))
        return f"PT-{num:02d}" if num < 100 else f"PT-{num}"
    return text


def normalize_patient_name(raw: Any) -> str:
    """Trim and collapse whitespace in lowercase (e.g. '  Raj  Kumar ' -> 'raj kumar')."""
    return re.sub(r"\s+", " ", str(raw or "").strip()).lower()


def extract_record_pid(row: Dict[str, Any]) -> Any:
    return row.get("patient_id") if row.get("patient_id") is not None else row.get("patientId")


def extract_record_name(row: Dict[str, Any]) -> Any:
    return row.get("patient_name") if row.get("patient_name") is not None else row.get("patientName")


class PredictionDatabase:
    """MongoDB persistence with seamless fallback to local_history.json when offline."""

    def __init__(
        self,
        mongo_uri: str = MONGO_URI,
        db_name: str = MONGO_DB_NAME,
        collection_name: str = MONGO_COLLECTION,
        local_path: Path = LOCAL_HISTORY_PATH,
    ) -> None:
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.collection_name = collection_name
        self.local_path = local_path
        self._lock = threading.Lock()
        self._client: Optional[MongoClient] = None
        self._collection = None
        self.storage_mode = "local_json"
        self._connect()

    def _connect(self) -> None:
        try:
            client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            self._client = client
            self._collection = client[self.db_name][self.collection_name]
            self._collection.create_index([("patient_id", ASCENDING), ("created_at", ASCENDING)])
            self._collection.create_index([("created_at", DESCENDING)])
            self.storage_mode = "mongodb"
        except Exception:
            self._client = None
            self._collection = None
            self.storage_mode = "local_json"
            self._ensure_local_file()

    def _ensure_local_file(self) -> None:
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.local_path.exists():
            self.local_path.write_text("[]", encoding="utf-8")

    def _read_local(self) -> List[Dict[str, Any]]:
        self._ensure_local_file()
        try:
            data = json.loads(self.local_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _write_local(self, rows: List[Dict[str, Any]]) -> None:
        self._ensure_local_file()
        self.local_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    @staticmethod
    def _clean_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = dict(doc)
        cleaned.pop("_id", None)
        return cleaned

    def save_prediction(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a new prediction scan record and return the stored document."""
        record = dict(payload)
        record.setdefault("scan_id", f"SCN-{uuid.uuid4().hex[:10].upper()}")
        record.setdefault("created_at", datetime.now(timezone.utc).isoformat())

        with self._lock:
            if self._collection is not None:
                try:
                    self._collection.insert_one(dict(record))
                    record["storage_backend"] = "mongodb"
                    return self._clean_doc(record)
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            rows = self._read_local()
            record["storage_backend"] = "local_json"
            rows.append(self._clean_doc(record))
            self._write_local(rows)
            return self._clean_doc(record)

    def get_history(
        self,
        limit: int = 100,
        search: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List recent scans ordered newest first with optional search/stage filter."""
        with self._lock:
            if self._collection is not None:
                try:
                    query: Dict[str, Any] = {}
                    if stage:
                        query["stage"] = stage
                    if search:
                        regex = {"$regex": search, "$options": "i"}
                        query["$or"] = [
                            {"patient_id": regex},
                            {"patient_name": regex},
                            {"scan_id": regex},
                            {"prediction_label": regex},
                            {"triage_recommendation": regex},
                        ]
                    cursor = (
                        self._collection.find(query, {"_id": 0})
                        .sort("created_at", DESCENDING)
                        .limit(max(1, limit))
                    )
                    return list(cursor)
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            rows = self._read_local()
            if stage:
                rows = [r for r in rows if r.get("stage") == stage]
            if search:
                q = search.strip().lower()
                rows = [
                    r
                    for r in rows
                    if any(
                        q in str(r.get(k, "")).lower()
                        for k in (
                            "patient_id",
                            "patient_name",
                            "scan_id",
                            "prediction_label",
                            "triage_recommendation",
                        )
                    )
                ]
            rows.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
            return [self._clean_doc(r) for r in rows[: max(1, limit)]]

    def get_patient_timeline(self, patient_id: str) -> List[Dict[str, Any]]:
        """Return longitudinal scans for one patient ordered chronologically."""
        target_pid = normalize_patient_id(patient_id)
        with self._lock:
            if self._collection is not None:
                try:
                    docs = list(self._collection.find({}, {"_id": 0}).sort("created_at", ASCENDING))
                    return [
                        self._clean_doc(r)
                        for r in docs
                        if normalize_patient_id(extract_record_pid(r)) == target_pid
                    ]
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            rows = [
                r
                for r in self._read_local()
                if normalize_patient_id(extract_record_pid(r)) == target_pid
            ]
            rows.sort(key=lambda r: str(r.get("created_at", "")))
            return [self._clean_doc(r) for r in rows]

    def find_patient_records_by_id(self, patient_id: str) -> List[Dict[str, Any]]:
        """Return all stored scans matching canonical patient_id (newest first)."""
        target_pid = normalize_patient_id(patient_id)
        if not target_pid:
            return []
        matched: List[Dict[str, Any]] = []
        with self._lock:
            if self._collection is not None:
                try:
                    cursor = self._collection.find(
                        {},
                        {
                            "_id": 0,
                            "patient_id": 1,
                            "patientId": 1,
                            "patient_name": 1,
                            "patientName": 1,
                            "scan_id": 1,
                            "stage": 1,
                            "created_at": 1,
                        },
                    ).sort("created_at", DESCENDING)
                    for doc in cursor:
                        if normalize_patient_id(extract_record_pid(doc)) == target_pid:
                            matched.append(self._clean_doc(doc))
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            # Always check local JSON fallback too so no offline-saved record is missed
            local_rows = self._read_local()
            seen_scan_ids = {r.get("scan_id") for r in matched if r.get("scan_id")}
            for r in local_rows:
                if normalize_patient_id(extract_record_pid(r)) == target_pid:
                    sid = r.get("scan_id")
                    if not sid or sid not in seen_scan_ids:
                        matched.append(self._clean_doc(r))
                        if sid:
                            seen_scan_ids.add(sid)

        matched.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        return matched

    @staticmethod
    def _compute_registry_summary(
        rows: List[Dict[str, Any]], storage_mode: str
    ) -> Dict[str, Any]:
        # Sort newest first so latest scan determines last_registered_id & registered owner
        ordered = sorted(
            rows,
            key=lambda r: str(r.get("created_at", "")),
            reverse=True,
        )

        last_registered_id: Optional[str] = None
        last_registered_name: Optional[str] = None
        patients_map: Dict[str, str] = {}

        highest_num = -1
        highest_id: Optional[str] = None

        for row in ordered:
            raw_pid = extract_record_pid(row)
            if not str(raw_pid or "").strip():
                continue
            canon_pid = normalize_patient_id(raw_pid)
            raw_name = (
                re.sub(r"\s+", " ", str(extract_record_name(row) or "").strip())
                or "Anonymous Patient"
            )

            if last_registered_id is None:
                last_registered_id = canon_pid
                last_registered_name = raw_name

            if canon_pid not in patients_map:
                patients_map[canon_pid] = raw_name

            match = re.match(r"^PT[-_ ]?(\d+)$", canon_pid)
            if match:
                num = int(match.group(1))
                if num > highest_num:
                    highest_num = num
                    highest_id = f"PT-{num:02d}" if num < 100 else f"PT-{num}"

        if highest_num >= 0:
            next_num = highest_num + 1
            next_suggested_id = f"PT-{next_num:02d}" if next_num < 100 else f"PT-{next_num}"
        else:
            next_suggested_id = "PT-01"

        return {
            "storage_mode": storage_mode,
            "total_records": len(ordered),
            "unique_patients": len(patients_map),
            "last_registered_id": last_registered_id,
            "last_registered_name": last_registered_name,
            "highest_id": highest_id,
            "next_suggested_id": next_suggested_id,
            "patients": patients_map,
        }

    def get_patient_registry_info(self) -> Dict[str, Any]:
        """Inspect all stored scans to compute last registered ID, highest PT-<num>, and next sequence ID."""
        with self._lock:
            rows: List[Dict[str, Any]] = []
            mode = self.storage_mode
            if self._collection is not None:
                try:
                    cursor = self._collection.find(
                        {},
                        {
                            "_id": 0,
                            "patient_id": 1,
                            "patientId": 1,
                            "patient_name": 1,
                            "patientName": 1,
                            "created_at": 1,
                        },
                    )
                    rows = list(cursor)
                    mode = "mongodb"
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"
                    mode = "local_json"

            if not rows:
                rows = self._read_local()
            else:
                local_rows = self._read_local()
                if local_rows:
                    rows.extend(local_rows)

            return self._compute_registry_summary(rows, mode)

    def delete_record(self, scan_id: str) -> bool:
        """Delete a single scan by scan_id or _id from MongoDB and local JSON fallback."""
        sid = str(scan_id or "").strip()
        if not sid:
            return False
        deleted_any = False
        with self._lock:
            if self._collection is not None:
                try:
                    clauses: List[Dict[str, Any]] = [{"scan_id": sid}, {"_id": sid}]
                    if ObjectId.is_valid(sid):
                        clauses.append({"_id": ObjectId(sid)})
                    res = self._collection.delete_many({"$or": clauses})
                    if res.deleted_count > 0:
                        deleted_any = True
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            rows = self._read_local()
            kept = [
                r
                for r in rows
                if str(r.get("scan_id", "")).strip() != sid
                and str(r.get("_id", "")).strip() != sid
            ]
            if len(kept) < len(rows):
                self._write_local(kept)
                deleted_any = True
        return deleted_any

    def delete_patient_records(
        self, patient_id: str, patient_name: Optional[str] = None
    ) -> int:
        """Delete all scans matching canonical patient_id (and optional patient_name) from MongoDB & local JSON."""
        target_pid = normalize_patient_id(patient_id)
        if not target_pid:
            return 0
        target_name = normalize_patient_name(patient_name) if patient_name else None

        def _matches(row: Dict[str, Any]) -> bool:
            if normalize_patient_id(extract_record_pid(row)) != target_pid:
                return False
            if target_name:
                return normalize_patient_name(extract_record_name(row)) == target_name
            return True

        deleted_total = 0
        with self._lock:
            if self._collection is not None:
                try:
                    docs = list(
                        self._collection.find(
                            {},
                            {
                                "_id": 1,
                                "scan_id": 1,
                                "patient_id": 1,
                                "patientId": 1,
                                "patient_name": 1,
                                "patientName": 1,
                            },
                        )
                    )
                    ids_to_delete = [d["_id"] for d in docs if _matches(d) and "_id" in d]
                    if ids_to_delete:
                        res = self._collection.delete_many({"_id": {"$in": ids_to_delete}})
                        deleted_total += int(res.deleted_count)
                except PyMongoError:
                    self._collection = None
                    self.storage_mode = "local_json"

            rows = self._read_local()
            kept = [r for r in rows if not _matches(r)]
            local_removed = len(rows) - len(kept)
            if local_removed > 0:
                self._write_local(kept)
                deleted_total += local_removed

        return deleted_total


db = PredictionDatabase()
