"""String metrics: every digit, decimal point and leading zero counts."""
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]

def string_metrics(records):
    n = len(records)
    errors = sum(edit_distance(x["target"], x["prediction"]) for x in records)
    chars = sum(len(x["target"]) for x in records)
    return {"count": n, "exact": sum(x["target"] == x["prediction"] for x in records) / max(n, 1),
            "cer": errors / max(chars, 1), "character_errors": errors, "characters": chars}

def box_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = iw * ih
    return intersection / max(1e-8, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
