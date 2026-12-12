import json
import unittest
from fractions import Fraction
from pathlib import Path
import tempfile

from annealcensus.replica_exchange import (
    IncompleteInput, ReportLedger, ScheduleInfeasible, compare_reports,
    load_exchange_input, main, parse_planning, plan_schedule, reports_from_result,
    run_exchange, simulate,
)


def base_data(**overrides):
    data = {
        "temperatures": [0.0, 0.5, 1.0],
        "observations": [[1, 0], [0, 1]],
        "target_temperature": 1.0,
        "pairs": [
            {"pair": [0, 1], "cost": 1, "minimum_attempts": 1},
            {"pair": [1, 2], "cost": 3, "minimum_attempts": 1},
        ],
        "rounds": [
            {"allowed_pairs": [[0, 1], [1, 2]], "budget": 10},
            {"allowed_pairs": [[0, 1], [1, 2]], "budget": 10},
        ],
        "initial_states": [0, 1, 2],
        "move_rules": "identity",
        "random_sequences": [[], [], []],
        "acceptance_probabilities": {
            "0-1": {"0|1": "1/2", "0|2": "1"},
            "1-2": {"0|2": "1", "2|1": "1"},
        },
        "exchange_quantiles": {"0:0-1": "0", "1:1-2": "0"},
    }
    data.update(overrides)
    return data


class SchedulerTests(unittest.TestCase):
    def test_cheapest_matching_schedule(self):
        problem = parse_planning(base_data())
        schedule = plan_schedule(problem)
        self.assertEqual(schedule.total_cost, Fraction(4))
        self.assertEqual([a.edge_id for a in schedule.rounds[0]], ["0-1"])
        self.assertEqual([a.edge_id for a in schedule.rounds[1]], ["1-2"])
        self.assertEqual(schedule.attempt_counts(), {"0-1": 1, "1-2": 1})

    def test_adjacent_requirements_need_separate_rounds(self):
        data = base_data()
        data["rounds"] = [{"allowed_pairs": [[0, 1], [1, 2]], "budget": 100}]
        data["pairs"] = [
            {"pair": [0, 1], "cost": 1, "minimum_attempts": 1},
            {"pair": [1, 2], "cost": 1, "minimum_attempts": 1},
        ]
        with self.assertRaises(ScheduleInfeasible):
            plan_schedule(parse_planning(data))

    def test_budget_and_once_per_round_are_enforced(self):
        data = base_data()
        data["temperatures"] = [0, 1]
        data["target_temperature"] = 1
        data["pairs"] = [{"pair": [0, 1], "cost": 10, "minimum_attempts": 1}]
        data["rounds"] = [{"allowed_pairs": [[0, 1]], "budget": 5}]
        with self.assertRaises(ScheduleInfeasible):
            plan_schedule(parse_planning(data))

        data["rounds"] = [{"allowed_pairs": [[0, 1]], "budget": 100}]
        data["pairs"][0]["minimum_attempts"] = 2
        with self.assertRaises(ScheduleInfeasible):
            plan_schedule(parse_planning(data))

    def test_zero_requirements_allows_empty_cheapest_schedule(self):
        data = base_data()
        data["pairs"] = [
            {"pair": [0, 1], "cost": 5, "minimum_attempts": 0},
            {"pair": [1, 2], "cost": 7, "minimum_attempts": 0},
        ]
        schedule = plan_schedule(parse_planning(data))
        self.assertEqual(schedule.total_cost, 0)
        self.assertTrue(all(not round_ for round_ in schedule.rounds))


class ExecutionTests(unittest.TestCase):
    def test_boundary_equality_rejects_and_acceptance_swaps(self):
        for quantile, accepted, target_state in [
            ("1/2", False, 1),
            ("1/3", True, 0),
        ]:
            data = {
                "temperatures": [0, 1],
                "observations": [[1]],
                "target_temperature": 1,
                "pairs": [{"pair": [0, 1], "cost": 1, "minimum_attempts": 1}],
                "rounds": [{"allowed_pairs": [[0, 1]], "budget": 10}],
                "initial_states": [0, 1],
                "move_rules": "identity",
                "random_sequences": [[], []],
                "acceptance_probabilities": {"0-1": {"0|1": "1/2"}},
                "exchange_quantiles": {"0:0-1": quantile},
            }
            result = run_exchange(data)
            attempt = result.rounds[0].attempts[0]
            self.assertIs(attempt.accepted, accepted)
            self.assertEqual(result.rounds[0].final_states[1], target_state)
            self.assertEqual(result.gradient[0], Fraction(1) - target_state)

    def test_missing_probability_and_quantile_are_incomplete(self):
        data = base_data()
        data["exchange_quantiles"] = {"0:0-1": "0"}
        data["acceptance_probabilities"] = {"0-1": {}, "1-2": {}}
        with self.assertRaises(IncompleteInput) as cm:
            run_exchange(data)
        codes = {issue.code for issue in cm.exception.issues}
        self.assertIn("missing_quantile", codes)
        self.assertIn("missing_probability", codes)

        data = base_data()
        data["acceptance_probabilities"] = {}
        with self.assertRaises(IncompleteInput) as cm:
            run_exchange(data)
        self.assertIn("missing_probability", {i.code for i in cm.exception.issues})

    def test_temperature_random_stream_is_not_carried_by_replica(self):
        def flip_random(temperature, state, draws):
            bit = draws.bit_choice(2)
            return state ^ (1 << bit)

        data = base_data()
        data["observations"] = [[1, 1]]
        data["target_temperature"] = 2
        data["initial_states"] = [0, 0, 0]
        data["move_rules"] = [flip_random] * 3
        # Each temperature has one scalar bit-choice per round.
        data["random_sequences"] = [
            [0, 1],  # temp 0: r0 flip bit0 0->1; r1 flip bit1 on state 2 ->0
            [1, 0],  # temp 1: r0 flip bit1 0->2; r1 flip bit0 on state 1 ->0
            [0, 1],  # temp 2: r0 flip bit0 0->1; r1 flip bit1 on state 1 ->3
        ]
        data["acceptance_probabilities"] = {
            "0-1": {"1|2": "1"},
            "1-2": {"0|3": "1"},
        }
        data["exchange_quantiles"] = {"0:0-1": "0", "1:1-2": "0"}
        result = run_exchange(data)
        r0, r1 = result.rounds
        self.assertEqual(r0.moved_states, (1, 2, 1))
        self.assertEqual(r0.final_states, (2, 1, 1))
        self.assertEqual(r0.replica_ids, (1, 0, 2))
        # After r0, replica 1 (initial id 1) resides at temperature 0 and uses
        # temperature 0's round-1 stream; replica 0 resides at temperature 1.
        self.assertEqual(r1.moved_states, (0, 0, 3))
        self.assertEqual(r1.final_states, (0, 3, 0))
        self.assertEqual(r1.replica_ids, (1, 2, 0))
        self.assertEqual(result.replica_temperature_history(),
                         {"0": [1, 2], "1": [0, 0], "2": [2, 1]})
        # Confirmed target-temp states are 1 in round 0 and 0 in round 1.
        self.assertEqual(result.gradient, (Fraction(1, 2), Fraction(1)))

    def test_reports_shuffle_duplicates_and_pending_exclusion(self):
        result = run_exchange(base_data())
        reports = reports_from_result(result)
        shuffled = [reports[1], reports[0], dict(reports[0]), dict(reports[1])]
        reconciliation = compare_reports(result, shuffled)
        self.assertTrue(reconciliation.ok, reconciliation.mismatches)
        self.assertEqual(reconciliation.counted_rounds, (0, 1))
        self.assertEqual(reconciliation.duplicate_receipts, 2)

        ledger = ReportLedger(result.schedule, result.target_index, result.initial_replica_ids)
        pending = dict(reports[0])
        pending["status"] = "pending"
        pending["confirmed"] = False
        pending["exchanges"] = []
        receipt = ledger.submit(pending)
        self.assertFalse(receipt.counted)
        self.assertEqual(ledger.confirmed_rounds, ())
        self.assertIsNone(ledger.gradient(result.observations))
        ledger.submit(reports[0])
        ledger.submit(reports[1])
        self.assertEqual(ledger.confirmed_rounds, (0, 1))
        self.assertEqual(ledger.gradient(result.observations), result.gradient)


class CliTests(unittest.TestCase):
    def test_cli_run_and_reconcile(self):
        data = base_data()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            report_path = root / "reports.json"
            output_path = root / "output.json"
            input_path.write_text(json.dumps(data), encoding="utf-8")
            result = run_exchange(data)
            reports = reports_from_result(result)
            report_path.write_text(json.dumps({"reports": reports}), encoding="utf-8")
            rc = main(["run", "--input", str(input_path), "--output", str(output_path),
                       "--reconcile-reports", str(report_path), "--shuffle-reports",
                       "--duplicate-reports", "1"])
            self.assertEqual(rc, 0)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "completed")
            self.assertTrue(payload["reconciliation"]["ok"])
            self.assertEqual(payload["reconciliation"]["duplicate_receipts"], 2)

    def test_cli_incomplete_exit_code(self):
        data = base_data()
        data["exchange_quantiles"] = {}
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "out.json"
            input_path.write_text(json.dumps(data), encoding="utf-8")
            rc = main(["run", "-i", str(input_path), "-o", str(output_path)])
            self.assertEqual(rc, 4)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "incomplete")
            self.assertTrue(payload["issues"])
            self.assertEqual(payload["schedule"]["total_cost"], 4)


class ChineseAliasTests(unittest.TestCase):
    def test_chinese_contract_keys_are_accepted(self):
        data = {
            "温度": [0, 1],
            "目标温度": 1,
            "二元观测": [[1]],
            "相邻温度对": [{"温度对": [0, 1], "费用": 2, "最少尝试次数": 1}],
            "轮次": [{"允许尝试交换的相邻温度对": [[0, 1]], "本轮费用上限": 5}],
            "初态": [0, 1],
            "单温移动规则": "identity",
            "分温度随机序列": [[], []],
            "有理接受概率": {"0-1": {"0|1": "1/2"}},
            "交换分位": {"0:0-1": "1/3"},
        }
        result = run_exchange(data)
        self.assertEqual(result.gradient, (Fraction(1) - 0,))
        self.assertTrue(result.rounds[0].attempts[0].accepted)
        ledger = ReportLedger(result.schedule, result.target_index, result.initial_replica_ids)
        receipt = ledger.submit({"轮次": 0, "状态": "confirmed", "目标状态": 0,
                                 "副本温度": {"0": 1, "1": 0},
                                 "交换结果": [{"温度对": [0, 1], "接受": True}]})
        self.assertTrue(receipt.counted)
        self.assertEqual(ledger.gradient(result.observations), result.gradient)


if __name__ == "__main__":
    unittest.main()
