"""Object tracking & probable cross-frame match association service.

Distinguishes strictly between:
1. `confirmed_track`: continuous multi-frame tracker association (`track_id` from
   `IoUCentroidTracker`).
2. `probable_match`: cross-frame heuristic association across track breaks or
   text-only frames, requiring strictly positive elapsed time (`gap > 0`) and
   never merging two simultaneously observed objects in the same frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from drone_analyst.models import DetectedObject
from drone_analyst.vision.tracker import TrackedObject

_COLOR_WORDS = {
    "red", "blue", "white", "black", "silver", "gray", "grey",
    "green", "yellow", "orange", "dark", "brown",
}
_VEHICLE_SYNONYMS = {
    "pickup": "truck",
    "suv": "car",
    "sedan": "car",
    "van": "van",
    "forklift": "forklift",
    "truck": "truck",
    "car": "car",
    "vehicle": "vehicle",
}
_PERSON_SYNONYMS = {"person", "pedestrian", "individual", "man", "woman", "intruder", "worker"}


def normalize_descriptor(class_name: str, descriptor: str = "") -> str:
    """Build a canonical descriptor key such as 'blue truck' or 'person'."""
    text = f"{descriptor} {class_name}".lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    colors = [t for t in tokens if t in _COLOR_WORDS]
    base = class_name.lower().strip()
    for t in tokens:
        if t in _VEHICLE_SYNONYMS:
            base = _VEHICLE_SYNONYMS[t]
            break
        if t in _PERSON_SYNONYMS:
            base = "person"
            break
    if colors:
        return f"{colors[0]} {base}"
    return base


@dataclass(slots=True)
class _EntityMemory:
    probable_match_id: str
    class_name: str
    canonical_descriptor: str
    last_timestamp: float
    last_zone: str
    last_track_id: int | None
    last_frame_key: str = ""
    observations: int = 1


class CrossFrameEntityLinker:
    """Associates visual tracks and semantic objects across frames without same-frame merging."""

    def __init__(self, max_probable_gap_seconds: float = 3600.0) -> None:
        self.max_probable_gap_seconds = max_probable_gap_seconds
        self._track_to_entity: dict[int, str] = {}
        self._entities: dict[str, _EntityMemory] = {}
        self._counter = 0

    def _new_entity_id(self, class_name: str) -> str:
        self._counter += 1
        prefix = "VEH" if class_name in _VEHICLE_SYNONYMS else "OBJ"
        return f"PM-{prefix}-{self._counter:03d}"

    def link_cv_tracks(
        self,
        tracks: list[TrackedObject],
        timestamp: float,
        zone: str,
        frame_id: str = "",
    ) -> list[DetectedObject]:
        """Convert continuous visual tracks into confirmed/probable DetectedObjects."""
        frame_key = frame_id or f"ts:{timestamp}"
        results: list[DetectedObject] = []
        for track in tracks:
            cls_name = track.detection.class_name.lower()
            canonical = normalize_descriptor(cls_name)
            tid = track.track_id

            if tid in self._track_to_entity:
                eid = self._track_to_entity[tid]
                mem = self._entities[eid]
                mem.last_timestamp = timestamp
                mem.last_zone = zone
                mem.last_frame_key = frame_key
                mem.observations += 1
                results.append(
                    DetectedObject(
                        track_id=tid,
                        class_name=cls_name,
                        confidence=round(track.detection.confidence, 3),
                        bbox=track.detection.bbox,
                        descriptor=canonical,
                        match_type="confirmed_track",
                        probable_match_id=eid,
                        match_confidence=1.0,
                        match_evidence=(
                            f"Continuous tracker ID #{tid} "
                            f"(trajectory={len(track.trajectory)} frames)"
                        ),
                    )
                )
                continue

            candidate = self._find_probable_candidate(
                cls_name, canonical, timestamp, zone, current_tid=tid, frame_key=frame_key
            )
            if candidate is not None:
                (eid, match_conf), evidence = candidate
                mem = self._entities[eid]
                mem.last_timestamp = timestamp
                mem.last_zone = zone
                mem.last_track_id = tid
                mem.last_frame_key = frame_key
                mem.observations += 1
                self._track_to_entity[tid] = eid
                results.append(
                    DetectedObject(
                        track_id=tid,
                        class_name=cls_name,
                        confidence=round(track.detection.confidence, 3),
                        bbox=track.detection.bbox,
                        descriptor=canonical,
                        match_type="probable_match",
                        probable_match_id=eid,
                        match_confidence=match_conf,
                        match_evidence=evidence,
                    )
                )
            else:
                eid = self._new_entity_id(cls_name)
                self._track_to_entity[tid] = eid
                self._entities[eid] = _EntityMemory(
                    probable_match_id=eid,
                    class_name=cls_name,
                    canonical_descriptor=canonical,
                    last_timestamp=timestamp,
                    last_zone=zone,
                    last_track_id=tid,
                    last_frame_key=frame_key,
                )
                results.append(
                    DetectedObject(
                        track_id=tid,
                        class_name=cls_name,
                        confidence=round(track.detection.confidence, 3),
                        bbox=track.detection.bbox,
                        descriptor=canonical,
                        match_type="confirmed_track",
                        probable_match_id=eid,
                        match_confidence=1.0,
                        match_evidence=f"Initial confirmed tracker ID #{tid}",
                    )
                )
        return results

    def link_semantic_objects(
        self,
        raw_objects: list[dict],
        timestamp: float,
        zone: str,
        frame_id: str = "",
    ) -> list[DetectedObject]:
        """Link objects parsed from simulated descriptions or VLM JSON (no tracker ID)."""
        frame_key = frame_id or f"ts:{timestamp}"
        results: list[DetectedObject] = []
        for obj in raw_objects:
            cls_name = str(obj.get("class_name", "unknown")).lower().strip()
            raw_desc = str(obj.get("descriptor", "")).strip()
            conf_val = max(0.0, min(1.0, float(obj.get("confidence", 0.85))))
            canonical = normalize_descriptor(cls_name, raw_desc)
            explicit_tid = obj.get("track_id")

            if explicit_tid is not None:
                tid = int(explicit_tid)
                if tid in self._track_to_entity and self._track_to_entity[tid] in self._entities:
                    eid = self._track_to_entity[tid]
                    mem = self._entities[eid]
                    mem.last_timestamp = timestamp
                    mem.last_zone = zone
                    mem.last_track_id = tid
                    mem.last_frame_key = frame_key
                    mem.observations += 1
                else:
                    eid = self._new_entity_id(cls_name)
                    self._track_to_entity[tid] = eid
                    self._entities[eid] = _EntityMemory(
                        probable_match_id=eid,
                        class_name=cls_name,
                        canonical_descriptor=canonical,
                        last_timestamp=timestamp,
                        last_zone=zone,
                        last_track_id=tid,
                        last_frame_key=frame_key,
                    )
                results.append(
                    DetectedObject(
                        track_id=tid,
                        class_name=cls_name,
                        confidence=conf_val,
                        descriptor=raw_desc or canonical,
                        match_type="confirmed_track",
                        probable_match_id=eid,
                        match_confidence=1.0,
                        match_evidence=f"Confirmed track_id #{tid} provided with frame",
                    )
                )
                continue

            candidate = self._find_probable_candidate(
                cls_name, canonical, timestamp, zone, current_tid=None, frame_key=frame_key
            )
            if candidate is not None:
                (eid, match_conf), evidence = candidate
                mem = self._entities[eid]
                mem.last_timestamp = timestamp
                mem.last_zone = zone
                mem.last_frame_key = frame_key
                mem.observations += 1
                results.append(
                    DetectedObject(
                        track_id=None,
                        class_name=cls_name,
                        confidence=conf_val,
                        descriptor=raw_desc or canonical,
                        match_type="probable_match",
                        probable_match_id=eid,
                        match_confidence=match_conf,
                        match_evidence=evidence,
                    )
                )
            else:
                eid = self._new_entity_id(cls_name)
                self._entities[eid] = _EntityMemory(
                    probable_match_id=eid,
                    class_name=cls_name,
                    canonical_descriptor=canonical,
                    last_timestamp=timestamp,
                    last_zone=zone,
                    last_track_id=None,
                    last_frame_key=frame_key,
                )
                results.append(
                    DetectedObject(
                        track_id=None,
                        class_name=cls_name,
                        confidence=conf_val,
                        descriptor=raw_desc or canonical,
                        match_type="unlinked",
                        probable_match_id=eid,
                        match_confidence=None,
                        match_evidence="First unlinked semantic observation (no visual tracker ID)",
                    )
                )
        return results

    def _find_probable_candidate(
        self,
        class_name: str,
        canonical_descriptor: str,
        timestamp: float,
        zone: str,
        current_tid: int | None,
        frame_key: str,
    ) -> tuple[tuple[str, float], str] | None:
        best_score = 0.0
        best_eid: str | None = None
        best_reason = ""

        for eid, mem in self._entities.items():
            # Never merge two observations from the exact same frame or simultaneous timestamp
            if mem.last_frame_key == frame_key:
                continue
            if current_tid is not None and mem.last_track_id == current_tid:
                continue
            gap = timestamp - mem.last_timestamp
            if gap <= 0.0 or gap > self.max_probable_gap_seconds:
                continue
            if mem.class_name != class_name and mem.canonical_descriptor != canonical_descriptor:
                continue

            score = 0.45
            reasons = [f"same class '{class_name}'"]
            if mem.canonical_descriptor == canonical_descriptor and " " in canonical_descriptor:
                score += 0.25
                reasons.append(f"matching descriptor '{canonical_descriptor}'")
            if mem.last_zone == zone:
                score += 0.15
                reasons.append(f"same zone '{zone}'")
            if gap <= 120.0:
                score += 0.05
                reasons.append(f"short gap ({gap:.1f}s)")
            else:
                reasons.append(f"time gap {gap:.1f}s")
            score = round(min(score, 0.90), 2)

            if score > best_score:
                best_score = score
                best_eid = eid
                best_reason = (
                    "Probable match (not confirmed same physical object): "
                    + ", ".join(reasons)
                )

        if best_eid is None:
            return None
        return (best_eid, best_score), best_reason
