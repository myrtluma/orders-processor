import unittest
from app.extraction.gliner_relex import assemble_orders


class AssemblyTests(unittest.TestCase):
    def test_two_orders(self):
        text = "Анна 111 20 Борис 222 30"
        messages = [{"id": 1, "text": text}]

        def ent(label, value):
            a = text.index(value)
            return dict(label=label, text=value, start=a, end=a + len(value))

        a, p, g, b, q, h = [
            ent(label, v)
            for label, v in [
                ("customer name", "Анна"),
                ("customer phone", "111"),
                ("guest count", "20"),
                ("customer name", "Борис"),
                ("customer phone", "222"),
                ("guest count", "30"),
            ]
        ]

        def rel(a, b, r):
            return dict(
                head=dict(type=a["label"], text=a["text"]),
                tail=dict(type=b["label"], text=b["text"]),
                relation=r,
            )

        result = assemble_orders(
            messages,
            [a, p, g, b, q, h],
            [
                rel(a, p, "has phone"),
                rel(b, q, "has phone"),
                rel(p, g, "same order"),
                rel(q, h, "same order"),
            ],
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["leads"], [{"name": "Анна", "phones": ["111"]}])
        self.assertEqual(result[1]["guest_count"], ["30"])
        merged = assemble_orders(
            messages,
            [a, p, g, b, q, h],
            [rel(a, p, "has phone"), rel(b, q, "has phone"), rel(p, q, "same order")],
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]["leads"]), 2)
        self.assertEqual(assemble_orders(messages, [a, g], []), [])


if __name__ == "__main__":
    unittest.main()
