# System & Workflow Diagrams

## 1. Independent End-to-End Architecture

```mermaid
flowchart LR
    V["Video / Simulated Frames"] --> VP["DroneVideoProcessor (OpenCV)"]
    TEL["Telemetry Simulator / Stream"] --> ASSOC["Timestamp Associator (bisect_left)"]
    ASSOC --> VP
    VP --> DET["ColorShapeDetector / UltralyticsDetector"]
    DET --> TRK["IoUCentroidTracker"]
    TRK --> SP["SpatialMonitor (video-time dwell, zones, lines, proximity)"]
    VP --> VLM["VLMClient (Gemini / OpenAI / Unavailable Fallback)"]
    TRK --> LINK["CrossFrameEntityLinker (same-frame safe)"]
    VLM --> LINK
    LINK --> ALERT["SecurityAlertEngine (ZoneInfo + Cooldown Dedup)"]
    SP --> ALERT
    ALERT --> DB[("Thread-Safe SQLite WAL + FTS5")]
    VP --> DB
    DB --> SUM["SessionSummarizer"]
    DB --> AGENT["LangChain Agent + @tools + Isolated Context"]
    AGENT --> UI["Streamlit Dashboard & FastAPI"]
    SUM --> UI
    DB --> UI
```

## 2. Deterministic Alert & Identity Flow

```mermaid
flowchart TD
    F["Frame @ timestamp t, zone Z"] --> T{"Continuous track_id?"}
    T -- Yes --> CT["confirmed_track (conf = 1.0)"]
    T -- No --> SF{"Same frame_key or gap <= 0?"}
    SF -- Yes --> UN["unlinked (new entity ID)"]
    SF -- No --> PM["Descriptor + Zone + Gap Match?"]
    PM -- Yes --> PMR["probable_match (conf <= 0.90 + evidence)"]
    PM -- No --> UN

    CT & PMR & UN --> R["Evaluate Deterministic Rules"]
    R --> R1["Person in restricted_zone"]
    R --> R2["Loitering >= threshold_seconds"]
    R --> R3["Restricted hours (configured ZoneInfo TZ)"]
    R --> R4["Repeated vehicle entry (>= 2 sightings)"]
    R --> R5["SpatialMonitor near-miss / line-cross"]

    R1 & R2 & R3 & R4 & R5 --> CD{"Within cooldown for dedup_key?"}
    CD -- Yes --> SUP["Suppress Duplicate Alert"]
    CD -- No --> EMIT["Persist SecurityAlert with evidence_json"]
```
