import unittest
from app.optimization.adapter import Budget, BudgetExhausted
from app.optimization.metric import score_example


class OptimizationTests(unittest.TestCase):
    def test_hard_budget(self):
        budget = Budget(2)
        budget.take("reflection")
        budget.take("extraction")
        with self.assertRaises(BudgetExhausted):
            budget.take("extraction")
        self.assertEqual(budget.report()["total_calls"], 2)

    def test_negative_examples(self):
        self.assertEqual(score_example([], [])[0], 1)
        self.assertEqual(score_example([], [], True)[0], 0)
        order = {
            "leads": [{"name": "Test", "phones": ["80000000000"]}],
            "source_message_ids": [1],
        }
        self.assertEqual(score_example([order], [])[0], 0)
        self.assertEqual(score_example([order], [order])[0], 1)


if __name__ == "__main__":
    unittest.main()
