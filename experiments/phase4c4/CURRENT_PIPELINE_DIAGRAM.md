# Phase 4C.3 digit-first pipeline

```mermaid
flowchart TD
    A["Full photograph"] --> B["EXIF-normalized RGB plus rotation views"]
    B --> C["RetinaNet detects individual digits and decimal candidates"]
    C --> D["Native score filtering and class-aware NMS"]
    D --> E["Reader cross-class duplicate suppression and digit row grouping"]
    E --> F["Reject multiple plausible readings"]
    E --> G["Generate two crops from each of up to three digit rows"]
    G --> H["Rerun the same digit detector on crops and compare readings"]
    H --> I["Check decimal placement and reading agreement across views"]
    I --> J["Candidate reading or rejection"]
```
