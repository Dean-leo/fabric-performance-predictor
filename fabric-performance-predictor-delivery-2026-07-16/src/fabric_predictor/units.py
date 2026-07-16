"""纺织数据的严格单位注册表与换算。

本模块只做量纲明确的单位换算，不根据数值范围猜测单位。英制换算使用
国际码（0.9144 m）和国际磅（0.45359237 kg）的精确定义；内部使用
``Decimal``，公开的单值接口最终返回便于 pandas/scikit-learn 使用的
``float``。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from numbers import Real
import re
from typing import Callable, Iterable


class UnitError(ValueError):
    """单位声明或换算不安全。"""


class UnknownUnitError(UnitError):
    """单位不在显式白名单中。"""


class IncompatibleUnitError(UnitError):
    """两个单位属于不同量纲。"""


# 1959 年国际码磅协定所采用的精确定义。
INTERNATIONAL_YARD_M = Decimal("0.9144")
INTERNATIONAL_POUND_KG = Decimal("0.45359237")
INTERNATIONAL_POUND_G = INTERNATIONAL_POUND_KG * Decimal(1000)
INTERNATIONAL_INCH_M = INTERNATIONAL_YARD_M / Decimal(36)

# 1 Ne = 每磅棉纱所含 840 国际码绞纱数；tex = 常数 / Ne。
NE_COTTON_TEX_CONSTANT = (
    INTERNATIONAL_POUND_G * Decimal(1000)
    / (Decimal(840) * INTERNATIONAL_YARD_M)
)


@dataclass(frozen=True)
class _UnitSpec:
    family: str
    to_base: Callable[[Decimal], Decimal]
    from_base: Callable[[Decimal], Decimal]
    positive_only: bool = False


def _linear(family: str, factor: Decimal | str, *, positive_only: bool = False) -> _UnitSpec:
    factor = Decimal(factor)
    return _UnitSpec(
        family=family,
        to_base=lambda value: value * factor,
        from_base=lambda value: value / factor,
        positive_only=positive_only,
    )


def _inverse(family: str, constant: Decimal) -> _UnitSpec:
    def invert(value: Decimal) -> Decimal:
        if value <= 0:
            raise UnitError("反向纱支 Nm/Ne 及其对应线密度必须大于 0。")
        return constant / value

    return _UnitSpec(family=family, to_base=invert, from_base=invert, positive_only=True)


def _temperature_celsius() -> _UnitSpec:
    return _UnitSpec("temperature", lambda value: value, lambda value: value)


def _temperature_fahrenheit() -> _UnitSpec:
    return _UnitSpec(
        "temperature",
        lambda value: (value - Decimal(32)) * Decimal(5) / Decimal(9),
        lambda value: value * Decimal(9) / Decimal(5) + Decimal(32),
    )


def _temperature_kelvin() -> _UnitSpec:
    return _UnitSpec(
        "temperature",
        lambda value: value - Decimal("273.15"),
        lambda value: value + Decimal("273.15"),
    )


# 每个族的基准单位分别为 tex、threads/cm、g/m²、mm、mm/s、fraction、
# °C、s、Pa 和 m²。
_UNIT_SPECS: dict[str, _UnitSpec] = {
    # 纱线线密度
    "tex": _linear("yarn_linear_density", "1", positive_only=True),
    "dtex": _linear("yarn_linear_density", "0.1", positive_only=True),
    "den": _linear("yarn_linear_density", Decimal(1) / Decimal(9), positive_only=True),
    "Nm": _inverse("yarn_linear_density", Decimal(1000)),
    "Ne (cotton, 840 yd/lb)": _inverse("yarn_linear_density", NE_COTTON_TEX_CONSTANT),
    # 经纬密
    "threads/10 cm": _linear("thread_density", "0.1"),
    "threads/cm": _linear("thread_density", "1"),
    "threads/in": _linear("thread_density", Decimal(1) / Decimal("2.54")),
    # 单位面积质量
    "g/m²": _linear("mass_per_area", "1"),
    "kg/m²": _linear("mass_per_area", "1000"),
    "oz/yd²": _linear(
        "mass_per_area",
        (INTERNATIONAL_POUND_G / Decimal(16)) / (INTERNATIONAL_YARD_M**2),
    ),
    # 厚度（长度）
    "mm": _linear("length", "1"),
    "µm": _linear("length", "0.001"),
    "cm": _linear("length", "10"),
    "in": _linear("length", "25.4"),
    "mil": _linear("length", "0.0254"),
    # 透气率：体积流量/面积等价于长度/时间，基准为 mm/s。
    "mm/s": _linear("air_permeability", "1"),
    "L/(m²·s)": _linear("air_permeability", "1"),
    "cm³/(cm²·s)": _linear("air_permeability", "10"),
    "ft³/(ft²·min)": _linear("air_permeability", "5.08"),
    "m³/(m²·s)": _linear("air_permeability", "1000"),
    "m³/(m²·min)": _linear(
        "air_permeability", Decimal(1000) / Decimal(60)
    ),
    # 比例
    "%": _linear("percentage", "0.01"),
    "fraction": _linear("percentage", "1"),
    # 温度
    "°C": _temperature_celsius(),
    "°F": _temperature_fahrenheit(),
    "K": _temperature_kelvin(),
    # 时间
    "s": _linear("time", "1"),
    "min": _linear("time", "60"),
    "h": _linear("time", "3600"),
    # 数据契约中的试验压差和面积。它们不是模型特征，但必须能校验量纲。
    "Pa": _linear("pressure", "1"),
    "kPa": _linear("pressure", "1000"),
    "m²": _linear("area", "1"),
    "cm²": _linear("area", "0.0001"),
    "mm²": _linear("area", "0.000001"),
    "in²": _linear("area", INTERNATIONAL_INCH_M**2),
}


def _unit_key(value: str) -> str:
    """生成只用于查表的键；不依此推断未知单位。"""
    text = value.strip().replace("μ", "u").replace("µ", "u")
    text = text.replace("²", "2").replace("³", "3")
    text = text.replace("^2", "2").replace("^3", "3")
    text = text.replace("⋅", "·").replace("•", "·").replace("*", "·")
    text = re.sub(r"\s+", "", text)
    text = text.replace("·", "")
    return text.casefold()


_ALIASES: dict[str, str] = {}


def _register(canonical: str, *aliases: str) -> None:
    for alias in (canonical, *aliases):
        key = _unit_key(alias)
        previous = _ALIASES.get(key)
        if previous is not None and previous != canonical:  # pragma: no cover - 开发期保护
            raise RuntimeError(f"单位别名冲突：{alias!r} 同时对应 {previous!r} 和 {canonical!r}")
        _ALIASES[key] = canonical


_register("tex")
_register("dtex")
_register("den", "denier")
_register("Nm", "Nm (metric)", "metric count")
_register(
    "Ne (cotton, 840 yd/lb)",
    "Ne",
    "Ne(cotton 840 yd/lb)",
    "Ne (cotton 840 yd/lb)",
    "Ne(cotton,840 yd/lb)",
    "cotton count",
)
_register("threads/10 cm", "thread/10 cm", "threads/10cm", "根/10 cm", "根/10cm")
_register("threads/cm", "thread/cm", "根/cm")
_register("threads/in", "thread/in", "threads/inch", "根/in")
_register("g/m²", "g/m2", "gsm")
_register("kg/m²", "kg/m2")
_register("oz/yd²", "oz/yd2")
_register("mm")
_register("µm", "μm", "um", "micrometre", "micrometer")
_register("cm")
_register("in", "inch")
_register("mil", "thou")
_register("mm/s")
_register("L/(m²·s)", "L/(m2*s)", "L/(m2 s)", "L/m2/s")
_register("cm³/(cm²·s)", "cm3/(cm2*s)", "cm3/(cm2 s)", "cm3/cm2/s")
_register("ft³/(ft²·min)", "ft3/(ft2*min)", "ft3/(ft2 min)", "ft3/ft2/min")
_register("m³/(m²·s)", "m3/(m2*s)", "m3/(m2 s)", "m3/m2/s")
_register("m³/(m²·min)", "m3/(m2*min)", "m3/(m2 min)", "m3/m2/min")
_register("%", "percent", "percentage")
_register("fraction", "proportion", "ratio")
_register("°C", "degC", "celsius")
_register("°F", "degF", "fahrenheit")
_register("K", "kelvin")
_register("s", "sec", "second", "seconds")
_register("min", "minute", "minutes")
_register("h", "hr", "hour", "hours")
_register("Pa", "pascal", "pascals")
_register("kPa")
_register("m²", "m2")
_register("cm²", "cm2")
_register("mm²", "mm2")
_register("in²", "in2", "inch2")


SUPPORTED_UNIT_FAMILIES: dict[str, tuple[str, ...]] = {
    family: tuple(
        canonical for canonical, spec in _UNIT_SPECS.items() if spec.family == family
    )
    for family in dict.fromkeys(spec.family for spec in _UNIT_SPECS.values())
}
SUPPORTED_UNITS: tuple[str, ...] = tuple(_UNIT_SPECS)

_FAMILY_ALIASES = {
    "ratio": "percentage",
    "proportion": "percentage",
    "areal_mass": "mass_per_area",
    "thickness": "length",
}


def normalize_unit(unit: str) -> str:
    """返回白名单中的规范单位；未知或空单位直接报错。"""
    if not isinstance(unit, str) or not unit.strip():
        raise UnknownUnitError("单位必须是非空字符串，系统不会猜测单位。")
    canonical = _ALIASES.get(_unit_key(unit))
    if canonical is None:
        raise UnknownUnitError(f"未知单位 {unit!r}；请使用显式支持的单位。")
    return canonical


def normalize_family(family: str) -> str:
    """规范化单位族名称。"""
    if not isinstance(family, str) or not family.strip():
        raise UnitError("单位族必须是非空字符串。")
    normalized = _FAMILY_ALIASES.get(family.strip(), family.strip())
    if normalized not in SUPPORTED_UNIT_FAMILIES:
        raise UnitError(f"未知单位族 {family!r}。")
    return normalized


def unit_family(unit: str) -> str:
    """返回单位所属的量纲族。"""
    return _UNIT_SPECS[normalize_unit(unit)].family


def units_for_family(family: str) -> tuple[str, ...]:
    """列出某单位族全部可选规范单位。"""
    return SUPPORTED_UNIT_FAMILIES[normalize_family(family)]


def units_compatible(left: str, right: str) -> bool:
    """两个已知单位是否属于同一族；未知单位仍会报错。"""
    return unit_family(left) == unit_family(right)


def require_unit_family(unit: str, expected_family: str) -> str:
    """校验单位族并返回规范单位。"""
    canonical = normalize_unit(unit)
    actual = _UNIT_SPECS[canonical].family
    expected = normalize_family(expected_family)
    if actual != expected:
        raise IncompatibleUnitError(
            f"单位 {unit!r} 属于 {actual}，但字段要求 {expected}。"
        )
    return canonical


def _as_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, Fraction)):
        raise UnitError(f"待换算值必须是实数，收到 {type(value).__name__}。")
    try:
        if isinstance(value, Decimal):
            result = value
        elif isinstance(value, Fraction):
            result = Decimal(value.numerator) / Decimal(value.denominator)
        else:
            result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise UnitError(f"无法把 {value!r} 解析为有限实数。") from exc
    if not result.is_finite():
        raise UnitError("单位换算拒绝 NaN 和正负 Infinity。")
    return result


def convert_decimal(value: object, from_unit: str, to_unit: str) -> Decimal:
    """严格换算并返回 Decimal，适合需要保留精确定义的调用方。"""
    source = normalize_unit(from_unit)
    target = normalize_unit(to_unit)
    source_spec = _UNIT_SPECS[source]
    target_spec = _UNIT_SPECS[target]
    if source_spec.family != target_spec.family:
        raise IncompatibleUnitError(
            f"不能把 {from_unit!r}（{source_spec.family}）换算为 "
            f"{to_unit!r}（{target_spec.family}）。"
        )
    numeric = _as_decimal(value)
    if (source_spec.positive_only or target_spec.positive_only) and numeric <= 0:
        raise UnitError("纱线线密度及反向纱支 Nm/Ne 必须大于 0。")
    base_value = source_spec.to_base(numeric)
    result = target_spec.from_base(base_value)
    if not result.is_finite():  # pragma: no cover - Decimal 运算的最后防线
        raise UnitError("单位换算产生了非有限结果。")
    return result


def convert_value(value: object, from_unit: str, to_unit: str) -> float:
    """严格换算单个有限实数，返回 float。"""
    return float(convert_decimal(value, from_unit, to_unit))


def convert_series(
    series,
    from_unit: str,
    to_unit: str,
    *,
    allow_missing: bool = False,
):
    """换算 pandas Series；默认连缺失值也拒绝。

    ``allow_missing`` 只供明确标记为演示数据的流程保留缺失值；所有实际
    参与换算的数仍通过 :func:`convert_value` 的有限值检查。
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - 项目依赖始终包含 pandas
        raise RuntimeError("convert_series 需要 pandas。") from exc

    if not isinstance(series, pd.Series):
        raise TypeError("convert_series 只接受 pandas.Series。")

    source = normalize_unit(from_unit)
    target = normalize_unit(to_unit)
    if not units_compatible(source, target):  # 保留清晰错误；理论上下一行也会检查
        raise IncompatibleUnitError(f"不能把 {from_unit!r} 换算为 {to_unit!r}。")

    def convert_item(item):
        if pd.isna(item):
            if allow_missing:
                return float("nan")
            raise UnitError(f"列 {series.name!r} 含缺失值，单位换算已阻断。")
        return convert_value(item, source, target)

    converted = series.map(convert_item)
    converted.name = series.name
    return converted


def convert_many(values: Iterable[object], from_unit: str, to_unit: str) -> list[float]:
    """换算普通可迭代对象；任一值非法则整体失败。"""
    return [convert_value(value, from_unit, to_unit) for value in values]

