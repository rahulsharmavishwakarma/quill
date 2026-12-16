"""Vesper Quill Bench builder: per-item verdicts and scores agree with the scorer."""

import gzip
import json

import pyarrow.parquet as pq

from quill.bench import main


def test_bench_tables(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    rows = [
        {
            "id": "a",
            "set": "fleurs_test",
            "lang": "en",
            "preset": "minimal",
            "input": "hello world",
            "reference": "Hello, world.",
        },
        {
            "id": "b",
            "set": "fleurs_test",
            "lang": "en",
            "preset": "minimal",
            "input": "i am here",
            "reference": "I am here.",
        },
    ]
    with gzip.open(pack / "eval.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    preds = tmp_path / "sys.jsonl"
    preds.write_text(
        json.dumps({"id": "a", "output": "Hello, world."})
        + "\n"
        + json.dumps({"id": "b", "output": "I am not here."})
        + "\n"
    )
    out = tmp_path / "bench"
    main([str(out), "--pack", str(pack), "--system", f"sys={preds}"])
    p = pq.read_table(out / "data" / "predictions.parquet").to_pylist()
    assert [(r["id"], r["fail"], r["exact"]) for r in p] == [("a", False, True), ("b", True, False)]
    s = [
        r
        for r in pq.read_table(out / "data" / "scores.parquet").to_pylist()
        if r["lang"] == "all" and r["scope"] == "full"
    ]
    assert s[0]["n"] == 2 and s[0]["fail"] == 50.0 and s[0]["exact"] == 50.0
    assert pq.read_table(out / "data" / "prompts.parquet").num_rows == 2
