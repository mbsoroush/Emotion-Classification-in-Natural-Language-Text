from scripts.results_table import markdown_tables

METRICS = {
    "systems": {"FaBERT, fast mode": {"test_macro_f1": 0.7, "ci95": [0.65, 0.75], "test_accuracy": 0.71}},
    "paired_differences_test": [{"A": "a", "B": "b", "diff": 0.12, "ci95": [0.09, 0.15]}],
    "per_seed_test_macro_f1": {"FaBERT": {"42": 0.7, "43": 0.71}},
}


def test_tables_contain_the_measured_numbers():
    text = markdown_tables(METRICS)
    assert "| FaBERT, fast mode | 0.700 | 0.650 - 0.750 | 0.710 |" in text
    assert "+0.120" in text and "seed 42" in text and "| FaBERT | 0.700 | 0.710 |" in text


def test_tables_work_without_the_optional_sections():
    assert "FaBERT" in markdown_tables({"systems": METRICS["systems"]})
