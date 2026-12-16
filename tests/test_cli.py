import json

from forlab.cli import main


def test_cli_run_and_pack(tmp_path, make_algo, capsys):
    algo = make_algo('''
inst = json.load(open(a.instance))
cs = inst["commodities"]["commodity_list"]
json.dump({"objective_value": sum(c["artificial_arc_cost"] * c["demand"] for c in cs),
           "commodities": [{"commodity_id": c["commodity_id"], "rejected": True, "path_arcs": []} for c in cs]},
          open(a.output, "w"))
''', name="barnhart2000")
    out = tmp_path / "r.json"
    assert main(["run", "barnhart2000", "--algo", str(algo), "--instance", "tiny_instance", "--time-limit", "10",
                 "--json", str(out)]) == 0
    assert json.loads(out.read_text())[0]["status"] == "feasible"
    assert main(["pack", str(algo.parent), "-o", str(tmp_path / "s.zip"), "--slugs", "barnhart2000"]) == 0


def test_cli_bench(tmp_path, make_algo):
    make_algo('json.dump({"objective_value": 0}, open(a.output, "w"))', name="barnhart2000")
    prefix = tmp_path / "bench"
    assert main(["bench", "barnhart2000", "--algo-root", str(tmp_path), "--instance", "tiny_instance",
                 "--time-limit", "10", "--out", str(prefix)]) == 0
    data = json.loads(prefix.with_suffix(".json").read_text())
    assert data["summary"]["problems"]["barnhart2000"]["feasible"] == 0
    assert "Overall mean score" in prefix.with_suffix(".md").read_text()
