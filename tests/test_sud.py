"""UD -> SUD through the Python API and the command line (the rules from reference/sud/conversions)."""

from pathlib import Path

import pytest

from rustypipe.__main__ import main
from rustypipe.sud import to_sud

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "reference" / "sud" / "conversions" / "grs"
GREW = ROOT / "reference" / "sud" / "grew"

pytestmark = pytest.mark.skipif(not RULES.is_dir(), reason=f"no conversion rules in {RULES}")

UD = ("# text = Děti pily mléko.\n"
      "1\tDěti\tdítě\tNOUN\t_\tCase=Nom\t2\tnsubj\t_\t_\n"
      "2\tpily\tpít\tVERB\t_\tVerbForm=Part\t0\troot\t_\t_\n"
      "3\tmléko\tmléko\tNOUN\t_\tCase=Acc\t2\tobj\t_\tSpaceAfter=No\n"
      "4\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_\n\n")
SUD = UD.replace("nsubj", "subj").replace("\tobj\t", "\tcomp:obj\t")


def test_text_and_folder(tmp_path):
    assert to_sud(text=UD, rules_dir=RULES, threads=2) == SUD

    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.conllu").write_text(UD, encoding="utf-8")
    assert to_sud(tmp_path / "in", output=tmp_path / "out", rules_dir=RULES) == [str(tmp_path / "out" / "a.conllu")]
    assert (tmp_path / "out" / "a.conllu").read_text(encoding="utf-8") == SUD


def test_command_line(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(UD, encoding="utf-8")
    assert main(["sud", str(source), "-o", str(tmp_path / "b.conllu"), "--rules-dir", str(RULES)]) == 0
    assert (tmp_path / "b.conllu").read_text(encoding="utf-8") == SUD


def test_missing_rules_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        to_sud(text=UD, models_dir=tmp_path, download=False)


@pytest.mark.skipif(not (GREW / "el_gud.sud.conllu").exists(), reason="no Grew reference output")
def test_identical_to_grew():
    source = ROOT / "reference" / "ud-2.17" / "el_gud-ud-test.conllu"
    assert to_sud(source, rules_dir=RULES) == (GREW / "el_gud.sud.conllu").read_text(encoding="utf-8")
