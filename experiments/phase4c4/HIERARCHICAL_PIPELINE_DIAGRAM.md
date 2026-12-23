# Phase 4C.4 independent hierarchy

```mermaid
flowchart TD
    A["Full photograph"] --> B["Stage 1 — One-class RetinaNet locates the LCD"]
    B --> C["Crop predicted LCD"]
    C --> D["Stage 2 — Separate one-class RetinaNet locates the main reading"]
    D --> E["Crop predicted reading with bounded context"]
    E --> F["Stage 3 — Frozen Phase 4C.3 digit and decimal detector"]
    F --> G["Cross-class digit NMS and existing reader checks"]
    G --> H["Reading candidate or digit-stage rejection"]
    B --> I["No screen or distinct screens — reject"]
    D --> J["No reading region — reject"]
```
