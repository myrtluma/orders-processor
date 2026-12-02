"""Local RAW extractor for the trained GLiNER-Relex model."""

from pathlib import Path
from time import perf_counter

LABELS = {
    "lead_name": "customer name",
    "lead_phone": "customer phone",
    "event_type": "event type",
    "event_date": "event date",
    "event_time": "event time",
    "region": "event region",
    "city": "event city",
    "guest_count": "guest count",
    "agent_id": "agent identifier",
    "agent_name": "agent name",
    "celebrants": "celebrant name",
    "occasion_date": "occasion date",
    "order_tags": "order tag",
}
RELATIONS = ["has phone", "same order"]


def assemble_orders(messages, entities, relations):
    """Use predicted links only, never gold labels or expected order counts."""
    text = "\n".join(m["text"] for m in messages)
    offsets = []
    pos = 0
    for m in messages:
        offsets.append((pos, pos + len(m["text"]), m["id"]))
        pos += len(m["text"]) + 1
    nodes = []
    for e in entities:
        a, b = e["start"], e["end"]
        if e["label"] in LABELS.values() and 0 <= a < b <= len(text):
            nodes.append((e["label"], a, b, text[a:b]))
    nodes = list(dict.fromkeys(nodes))
    phones = [i for i, n in enumerate(nodes) if n[0] == LABELS["lead_phone"]]
    parent = {i: i for i in phones}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def union(a, b):
        parent[root(b)] = root(a)

    def endpoint(e):
        candidates = [
            i
            for i, n in enumerate(nodes)
            if n[0] == e.get("type", e.get("label")) and n[3] == e.get("text")
        ]
        if "start" in e and "end" in e:
            exact = [i for i in candidates if nodes[i][1:3] == (e["start"], e["end"])]
            if exact:
                candidates = exact
        return candidates[0] if len(candidates) == 1 else None

    linked = {p: {p} for p in phones}
    owners = {p: set() for p in phones}
    for rel in relations:
        a, b = endpoint(rel["head"]), endpoint(rel["tail"])
        if a is None or b is None:
            continue
        if (
            rel["relation"] == "has phone"
            and a not in parent
            and b in parent
            and nodes[a][0] == LABELS["lead_name"]
        ):
            owners[b].add(a)
            linked[b].add(a)
        elif rel["relation"] == "same order":
            if a in parent:
                linked[a].add(b)
            if b in parent:
                linked[b].add(a)
            if a in parent and b in parent:
                union(a, b)
    for i, p in enumerate(phones):
        for q in phones[:i]:
            if nodes[p][3] == nodes[q][3] or owners[p] & owners[q]:
                union(p, q)
    groups = {}
    for p in phones:
        groups.setdefault(root(p), []).append(p)
    reverse = {v: k for k, v in LABELS.items()}
    orders = []
    for group in groups.values():
        members = set().union(*(linked[p] for p in group))
        order = {k: [] for k in LABELS if k not in ("lead_name", "lead_phone")}
        order["leads"] = []
        order["comment"] = None  # Not a trained label; no invented comment.
        by_name = {}
        for p in group:
            names = sorted(owners[p]) or [None]
            for name in names:
                # Separate unnamed phones; merge explicitly linked named contacts.
                key = ("unnamed", p) if name is None else ("named", name)
                lead = by_name.setdefault(
                    key,
                    {
                        "name": nodes[name][3] if name is not None else None,
                        "phones": [],
                    },
                )
                if nodes[p][3] not in lead["phones"]:
                    lead["phones"].append(nodes[p][3])
        order["leads"] = list(by_name.values())
        for i in sorted(members, key=lambda i: nodes[i][1]):
            label, a, b, value = nodes[i]
            field = reverse[label]
            if field not in ("lead_name", "lead_phone") and value not in order[field]:
                order[field].append(value)
        order["source_message_ids"] = list(
            dict.fromkeys(
                mid
                for lo, hi, mid in offsets
                if any(lo <= nodes[i][1] and nodes[i][2] <= hi for i in members)
            )
        )
        orders.append(order)
    return orders


class GLiNERRelexExtractor:
    def __init__(
        self,
        *,
        model_path,
        device="cpu",
        threshold=0.5,
        relation_threshold=0.5,
        capture_raw_response=False,
    ):
        from gliner import GLiNER

        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Модель не найдена: {path}")
        self.model_path = path.resolve()
        self.model = GLiNER.from_pretrained(
            str(path.resolve()), local_files_only=True
        ).to(device)
        self.model.eval()
        self.threshold = threshold
        self.relation_threshold = relation_threshold
        self.capture = capture_raw_response
        self.version = path.name

    def extract_group(self, messages):
        import torch

        start = perf_counter()
        text = "\n".join(m["text"] for m in messages)
        entities, relations = [], []
        if text.strip():
            with torch.inference_mode():
                es, rs = self.model.inference(
                    texts=[text],
                    labels=list(LABELS.values()),
                    relations=RELATIONS,
                    threshold=self.threshold,
                    relation_threshold=self.relation_threshold,
                    return_relations=True,
                    flat_ner=False,
                    batch_size=1,
                )
            entities, relations = es[0], rs[0]
        orders = assemble_orders(messages, entities, relations)
        metadata = {
            "provider": "gliner_relex",
            "model": self.version,
            "output_mode": "raw",
            "estimated_cost_rub": 0.0,
            "extraction_seconds": perf_counter() - start,
        }
        if self.capture:
            metadata.update(predicted_entities=entities, predicted_relations=relations)
        return {"orders": orders, "is_order": bool(orders), "metadata": metadata}
