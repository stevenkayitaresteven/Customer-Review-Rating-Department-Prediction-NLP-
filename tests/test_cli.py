import json

import pandas as pd

from review_nlp.cli import main

from .conftest import SPEC_EXAMPLE


def test_predict_json(saved_model, capsys):
    main(["predict", SPEC_EXAMPLE, "--stars", "5", "--json", "--model", str(saved_model)])
    result = json.loads(capsys.readouterr().out)
    assert result["rating"]["discrepancy"] is True


def test_predict_pretty(saved_model, capsys):
    main(["predict", SPEC_EXAMPLE, "--model", str(saved_model)])
    out = capsys.readouterr().out
    assert "Primary department" in out and "Late delivery" in out


def test_batch(saved_model, tmp_path):
    src = tmp_path / "in.csv"
    pd.DataFrame({"review": [SPEC_EXAMPLE, "Great kettle, fast shipping."], "stars": [5, 5]}).to_csv(src, index=False)
    out = tmp_path / "out.csv"
    main(["batch", "--input", str(src), "--output", str(out), "--text-column", "review",
          "--stars-column", "stars", "--model", str(saved_model)])
    preds = pd.read_csv(out)
    assert len(preds) == 2
    assert preds.loc[0, "rating_discrepancy"]


def test_generate(tmp_path, capsys):
    out = tmp_path / "syn.csv"
    main(["generate", "--n", "25", "--out", str(out)])
    assert len(pd.read_csv(out)) == 25
