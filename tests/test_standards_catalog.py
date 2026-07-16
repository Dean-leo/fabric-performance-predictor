"""标准目录的事实性与用途边界回归测试。"""

from datetime import date
import re

import pytest

from fabric_predictor.standards import (
    STANDARD_CATALOG,
    UnknownStandardError,
    get_standard,
    require_standard_topic,
)


def test_every_publication_date_is_an_official_full_date():
    full_date = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
    for record in STANDARD_CATALOG.values():
        assert full_date.fullmatch(record.publication_date), record.identifier
        # 同时确保字符串确实构成真实日历日期，而非仅格式相似。
        date.fromisoformat(record.publication_date)


@pytest.mark.parametrize(
    ("identifier", "publication_date", "effective_date", "url_suffix"),
    [
        (
            "GB/T 29256.5-2012",
            "2012-12-31",
            date(2013, 6, 1),
            "id=71F772D7EC49D3A7E05397BE0A0AB82A",
        ),
        (
            "GB/T 8693-2008",
            "2008-06-18",
            date(2009, 3, 1),
            "id=71F772D77B79D3A7E05397BE0A0AB82A",
        ),
        (
            "FZ/T 01036-2014",
            "2014-10-14",
            date(2015, 4, 1),
            "id=8B1827F22B66BB19E05397BE0A0AB44A",
        ),
    ],
)
def test_added_chinese_records_match_official_catalog(
    identifier, publication_date, effective_date, url_suffix
):
    record = get_standard(identifier)
    assert record.status == "current"
    assert record.publication_date == publication_date
    assert record.effective_date == effective_date
    assert record.official_url.startswith("https://std.samr.gov.cn/")
    assert record.official_url.endswith(url_suffix)


def test_only_measurement_standard_can_prove_yarn_measurement_method():
    measurement = require_standard_topic("GB/T 29256.5-2012", "yarn_linear_density")
    assert measurement.topic == "yarn_linear_density"

    # 标示制度和约整换算表不能被误填为实验测量方法。
    for identifier in ("GB/T 8693-2008", "FZ/T 01036-2014"):
        with pytest.raises(UnknownStandardError):
            require_standard_topic(identifier, "yarn_linear_density")


def test_precise_international_dates_are_not_placeholder_first_days():
    expected = {
        "ISO 9237:1995": "1995-06-01",
        "ASTM D737-18(2023)": "2023-06-28",
        "ISO 1144:2016": "2016-09-14",
        "ISO 7211-2:2024": "2024-08-22",
        "ISO 5084:1996": "1996-08-29",
        "ISO 3801:1977": "1977-09-01",
        "ISO 139:2005": "2005-01-04",
    }
    assert {
        identifier: STANDARD_CATALOG[identifier].publication_date
        for identifier in expected
    } == expected
