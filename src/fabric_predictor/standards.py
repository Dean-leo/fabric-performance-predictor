"""与当前模型字段有关的纺织标准目录。

目录状态核对日期为 2026-07-16，链接只指向 ISO、ASTM International、
国家标准全文公开系统或全国标准信息公共服务平台的官方页面。本模块故意
不转录压差、试验面积、调湿时长、取样数量等试验参数：这些参数必须来自
用户持有的正式标准文本和原始试验记录，不能由软件猜测。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re


AS_OF_DATE = date(2026, 7, 16)


class UnknownStandardError(ValueError):
    """标准号不在已核对目录中。"""


@dataclass(frozen=True)
class StandardRecord:
    identifier: str
    title_zh: str
    title_en: str
    organization: str
    topic: str
    status: str
    status_zh: str
    # 只记录官方页面给出的日期。ISO 页面正文通常只显示月份；若其官方
    # Life cycle 明确给出 60.60（published）的日，则采用该精确日期。
    publication_date: str
    effective_date: date | None
    official_url: str
    note: str = ""
    replaced_by: str | None = None
    supersedes: str | None = None
    verified_as_of: date = AS_OF_DATE

    @property
    def is_effective_on_as_of_date(self) -> bool:
        """是否已在核对日生效且未被目录中的替代日期淘汰。"""
        if self.effective_date is not None and self.effective_date > self.verified_as_of:
            return False
        if self.status in {"withdrawn", "superseded", "published_not_yet_effective"}:
            return False
        return True


STANDARD_CATALOG: dict[str, StandardRecord] = {
    "GB/T 5453-1997": StandardRecord(
        identifier="GB/T 5453-1997",
        title_zh="纺织品 织物透气性的测定",
        title_en="Textiles—Determination of the permeability of fabrics to air",
        organization="中国国家标准",
        topic="air_permeability",
        status="current",
        status_zh="现行；GB/T 5453-2025 将于 2027-03-01 全部代替",
        publication_date="1997-06-09",
        effective_date=date(1997, 12, 1),
        official_url=(
            "https://std.samr.gov.cn/gb/search/gbDetailed?"
            "id=71F772D7A651D3A7E05397BE0A0AB82A"
        ),
        replaced_by="GB/T 5453-2025",
        note="官方页面标注为等效采用 ISO 9237:1995。",
    ),
    "GB/T 5453-2025": StandardRecord(
        identifier="GB/T 5453-2025",
        title_zh="纺织品 织物透气性的测定",
        title_en="Textiles—Determination of the permeability of fabrics to air",
        organization="中国国家标准",
        topic="air_permeability",
        status="published_not_yet_effective",
        status_zh="已发布、即将实施；实施日期 2027-03-01",
        publication_date="2025-02-28",
        effective_date=date(2027, 3, 1),
        official_url=(
            "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?"
            "hcno=73855D2642D3789B64A3CF90E7C56E6C"
        ),
        supersedes="GB/T 5453-1997",
        note="官方页面标注为修改采用 ISO 9237:1995。核对日尚未实施。",
    ),
    "ISO 9237:1995": StandardRecord(
        identifier="ISO 9237:1995",
        title_zh="纺织品 织物透气性的测定",
        title_en="Textiles — Determination of the permeability of fabrics to air",
        organization="ISO",
        topic="air_permeability",
        status="current",
        status_zh="已发布；2023 年复审确认，版本仍现行",
        publication_date="1995-06-01",
        effective_date=None,
        official_url="https://www.iso.org/standard/16869.html",
    ),
    "ASTM D737-18(2023)": StandardRecord(
        identifier="ASTM D737-18(2023)",
        title_zh="纺织织物透气率标准试验方法",
        title_en="Standard Test Method for Air Permeability of Textile Fabrics",
        organization="ASTM International",
        topic="air_permeability",
        status="current",
        status_zh="Active（D737-18 于 2023 年重新批准）",
        publication_date="2023-06-28",
        effective_date=None,
        official_url="https://store.astm.org/d0737-18r23.html",
        note=(
            "ASTM 官方商店页标注 Active，并将 2023-06-28 列为 Last Updated；"
            "这里不把该日期解释成试验或生效日期。"
        ),
    ),
    "ISO 1144:2016": StandardRecord(
        identifier="ISO 1144:2016",
        title_zh="纺织品 线密度标示通用制度（特克斯制）",
        title_en="Textiles — Universal system for designating linear density (Tex System)",
        organization="ISO",
        topic="yarn_linear_density",
        status="current",
        status_zh="已发布；官方页面标注为确认状态，版本仍现行",
        publication_date="2016-09-14",
        effective_date=None,
        official_url="https://www.iso.org/standard/70774.html",
        note="这是线密度标示制度，不等同于一份具体样品的实测记录。",
    ),
    "GB/T 4743-2009": StandardRecord(
        identifier="GB/T 4743-2009",
        title_zh="纺织品 卷装纱 绞纱法线密度的测定",
        title_en=(
            "Textiles — Yarn from packages — Determination of linear density "
            "(mass per unit length) by the skein method"
        ),
        organization="中国国家标准",
        topic="yarn_linear_density",
        status="current",
        status_zh="现行",
        publication_date="2009-06-19",
        effective_date=date(2010, 2, 1),
        official_url=(
            "https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?"
            "hcno=E8B8B439FA771C555A8ADF686266EDD6"
        ),
        supersedes="GB/T 4743-1995",
    ),
    "GB/T 29256.5-2012": StandardRecord(
        identifier="GB/T 29256.5-2012",
        title_zh="纺织品 机织物结构分析方法 第5部分：织物中拆下纱线线密度的测定",
        title_en=(
            "Textiles — Woven fabrics — Construction — Methods of analysis — "
            "Part 5: Determination of linear density of yarn removed from fabric"
        ),
        organization="中国国家标准",
        topic="yarn_linear_density",
        status="current",
        status_zh="现行；2022-01-21 复审结论为继续有效",
        publication_date="2012-12-31",
        effective_date=date(2013, 6, 1),
        official_url=(
            "https://std.samr.gov.cn/gb/search/gbDetailed?"
            "id=71F772D7EC49D3A7E05397BE0A0AB82A"
        ),
        note=(
            "适用于从机织物中拆下的纱线；官方页面标注为修改采用 "
            "ISO 7211-5:1984。不能用卷装纱方法或单位换算表替代该实测方法。"
        ),
    ),
    "GB/T 8693-2008": StandardRecord(
        identifier="GB/T 8693-2008",
        title_zh="纺织品 纱线的标示",
        title_en="Textiles — Designation of yarns",
        organization="中国国家标准",
        topic="yarn_designation",
        status="current",
        status_zh="现行；2022-01-21 复审结论为继续有效",
        publication_date="2008-06-18",
        effective_date=date(2009, 3, 1),
        official_url=(
            "https://std.samr.gov.cn/gb/search/gbDetailed?"
            "id=71F772D77B79D3A7E05397BE0A0AB82A"
        ),
        supersedes="GB/T 8693-1988, GB/T 8694-1988",
        note=(
            "这是纱线标示基础标准，不是纱线线密度的实测方法；官方页面标注"
            "为修改采用 ISO 1139:1973。"
        ),
    ),
    "FZ/T 01036-2014": StandardRecord(
        identifier="FZ/T 01036-2014",
        title_zh="纺织品 以特克斯(Tex)制的约整值代替传统纱支的综合换算表",
        title_en="",
        organization="中国纺织行业标准（FZ）",
        topic="yarn_count_conversion",
        status="current",
        status_zh="现行",
        publication_date="2014-10-14",
        effective_date=date(2015, 4, 1),
        official_url=(
            "https://std.samr.gov.cn/hb/search/stdHBDetailed?"
            "id=8B1827F22B66BB19E05397BE0A0AB44A"
        ),
        supersedes="FZ/T 01036-1993",
        note=(
            "官方目录未提供英文名称。这是采用约整值的换算表，不是测量方法，"
            "也不能替代系统内基于单位定义的高精度计算。"
        ),
    ),
    "ISO 7211-2:2024": StandardRecord(
        identifier="ISO 7211-2:2024",
        title_zh="纺织品 机织物结构分析方法 第2部分：单位长度纱线根数的测定",
        title_en=(
            "Textiles — Methods for analysis of woven fabrics construction — "
            "Part 2: Determination of number of threads per unit length"
        ),
        organization="ISO",
        topic="thread_density",
        status="current",
        status_zh="已发布、现行",
        publication_date="2024-08-22",
        effective_date=None,
        official_url="https://www.iso.org/standard/86700.html",
        supersedes="ISO 7211-2:1984",
    ),
    "GB/T 4668-1995": StandardRecord(
        identifier="GB/T 4668-1995",
        title_zh="机织物密度的测定",
        title_en="Textiles — Woven fabrics — Determination of number of threads per unit length",
        organization="中国国家标准",
        topic="thread_density",
        status="current",
        status_zh="现行",
        publication_date="1995-12-08",
        effective_date=date(1996, 5, 1),
        official_url=(
            "https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?"
            "hcno=BB0F35B187045319A8047F02C5DBE448"
        ),
    ),
    "ISO 5084:1996": StandardRecord(
        identifier="ISO 5084:1996",
        title_zh="纺织品和纺织制品厚度的测定",
        title_en="Textiles — Determination of thickness of textiles and textile products",
        organization="ISO",
        topic="thickness",
        status="current",
        status_zh="已发布；2025 年复审确认，版本仍现行",
        publication_date="1996-08-29",
        effective_date=None,
        official_url="https://www.iso.org/standard/23348.html",
    ),
    "GB/T 3820-1997": StandardRecord(
        identifier="GB/T 3820-1997",
        title_zh="纺织品和纺织制品厚度的测定",
        title_en="Determination of thickness of textiles and textile products",
        organization="中国国家标准",
        topic="thickness",
        status="current",
        status_zh="现行；2022-01-21 复审结论为继续有效",
        publication_date="1997-10-09",
        effective_date=date(1998, 5, 1),
        official_url=(
            "https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?"
            "hcno=F13E3DE004A4A2D3B8B52C85F6B024C9"
        ),
        note="官方平台标注为等效采用 ISO 5084:1996。",
    ),
    "ISO 3801:1977": StandardRecord(
        identifier="ISO 3801:1977",
        title_zh="纺织品 机织物 单位长度质量和单位面积质量的测定",
        title_en=(
            "Textiles — Woven fabrics — Determination of mass per unit length "
            "and mass per unit area"
        ),
        organization="ISO",
        topic="mass_per_area",
        status="current",
        status_zh="已发布；2023 年复审确认，版本仍现行",
        publication_date="1977-09-01",
        effective_date=None,
        official_url="https://www.iso.org/standard/9335.html",
    ),
    "GB/T 4669-2008": StandardRecord(
        identifier="GB/T 4669-2008",
        title_zh="纺织品 机织物 单位长度质量和单位面积质量的测定",
        title_en=(
            "Textiles — Woven fabrics — Determination of mass per unit length "
            "and mass per unit area"
        ),
        organization="中国国家标准",
        topic="mass_per_area",
        status="current",
        status_zh="现行",
        publication_date="2008-08-06",
        effective_date=date(2009, 6, 1),
        official_url=(
            "https://openstd.samr.gov.cn/bzgk/std/newGbInfo?"
            "hcno=531DE82A840614255846157F4369461C"
        ),
        supersedes="GB/T 4669-1995",
    ),
    "ISO 139:2005": StandardRecord(
        identifier="ISO 139:2005",
        title_zh="纺织品 调湿和试验用标准大气",
        title_en="Textiles — Standard atmospheres for conditioning and testing",
        organization="ISO",
        topic="conditioning",
        status="current",
        status_zh="已发布；含 2011 年第1号修正案，2025 年复审确认后仍现行",
        publication_date="2005-01-04",
        effective_date=None,
        official_url="https://www.iso.org/standard/35179.html",
        note="相关修正案：ISO 139:2005/Amd 1:2011。",
    ),
    "GB/T 6529-2008": StandardRecord(
        identifier="GB/T 6529-2008",
        title_zh="纺织品 调湿和试验用标准大气",
        title_en="Textiles — Standard atmospheres for conditioning and testing",
        organization="中国国家标准",
        topic="conditioning",
        status="current",
        status_zh="现行；2022-01-21 复审结论为继续有效",
        publication_date="2008-06-18",
        effective_date=date(2009, 3, 1),
        official_url=(
            "https://std.samr.gov.cn/gb/search/gbDetailed?"
            "id=71F772D77638D3A7E05397BE0A0AB82A"
        ),
        note="官方平台标注为修改采用 ISO 139:2005。",
    ),
}


def _standard_key(identifier: str) -> str:
    text = identifier.strip().upper().replace("（", "(").replace("）", ")")
    text = re.sub(r"\s+", "", text)
    return text


_ALIASES = {_standard_key(identifier): identifier for identifier in STANDARD_CATALOG}
_ALIASES.update(
    {
        _standard_key("ASTM D737"): "ASTM D737-18(2023)",
        _standard_key("ASTM D737-18R23"): "ASTM D737-18(2023)",
        _standard_key("ASTM D0737-18R23"): "ASTM D737-18(2023)",
        _standard_key("ISO 139:2005/Amd 1:2011"): "ISO 139:2005",
        _standard_key("ISO 139:2005+Amd 1:2011"): "ISO 139:2005",
    }
)


def normalize_standard_id(identifier: str) -> str:
    """规范化已核对的标准号；未知标准直接报错。"""
    if not isinstance(identifier, str) or not identifier.strip():
        raise UnknownStandardError("标准号必须是非空字符串。")
    canonical = _ALIASES.get(_standard_key(identifier))
    if canonical is None:
        raise UnknownStandardError(
            f"标准 {identifier!r} 未列入截至 {AS_OF_DATE.isoformat()} 的已核对目录。"
        )
    return canonical


def get_standard(identifier: str) -> StandardRecord:
    """取得已核对标准记录。"""
    return STANDARD_CATALOG[normalize_standard_id(identifier)]


def is_known_standard(identifier: object, *, topic: str | None = None) -> bool:
    """供界面筛选使用；不会把未知文本当作标准。"""
    try:
        record = get_standard(identifier)  # type: ignore[arg-type]
    except (UnknownStandardError, TypeError):
        return False
    return topic is None or record.topic == topic


def standards_for_topic(topic: str) -> tuple[StandardRecord, ...]:
    """返回指定测量主题的全部已核对记录。"""
    return tuple(record for record in STANDARD_CATALOG.values() if record.topic == topic)


def require_standard_topic(identifier: str, allowed_topics: str | tuple[str, ...]) -> StandardRecord:
    """校验标准已知且适用于声明的测量主题。"""
    topics = (allowed_topics,) if isinstance(allowed_topics, str) else allowed_topics
    record = get_standard(identifier)
    if record.topic not in topics:
        raise UnknownStandardError(
            f"标准 {record.identifier} 属于 {record.topic}，不能用于要求的主题 {topics}。"
        )
    return record
