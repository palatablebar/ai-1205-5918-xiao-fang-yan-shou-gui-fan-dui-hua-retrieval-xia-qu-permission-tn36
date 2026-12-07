"""Shared domain lexicons and regexes for dialog rewriting and composite decomposition.

Keeping the vocabulary in one module lets ``query_decomposer`` and
``dialog_rewriter`` share the same building-part / fire-grade / facility
dictionaries without an import cycle.
"""

from __future__ import annotations

import re

BUILDING_CATEGORIES: tuple[str, ...] = (
    "一类高层公共建筑",
    "二类高层公共建筑",
    "涉密战备地下指挥所", "涉密地下指挥所",
    "地下轨道枢纽",
    "高层住宅",
    "丙类多层厂房",
    "丙类厂房",
    "地下汽车库",
    "地下车库",
    "养老设施",
    "老年人照料设施",
    "临港仓储",
    "民用建筑",
    "战备工程",
)

# Coarse part families used to detect a genuine building-part switch in a
# follow-up turn (e.g. 58m 一类高层公共建筑(地上) -> 地下车库).
CATEGORY_FAMILIES: dict[str, str] = {
    "一类高层公共建筑": "public_highrise",
    "二类高层公共建筑": "public_highrise",
    "民用建筑": "civil_building",
    "高层住宅": "residential",
    "地下车库": "garage_underground",
    "地下汽车库": "garage_underground",
    "汽车库": "garage",
    "丙类多层厂房": "industrial_factory",
    "丙类厂房": "industrial_factory",
    "工业厂房": "industrial_factory",
    "临港仓储": "industrial_storage",
    "综合体": "mixed_complex",
    "养老设施": "elderly_care",
    "老年人照料设施": "elderly_care",
    "地下轨道枢纽": "underground_transit",
    "涉密地下指挥所": "classified_underground",
    "涉密战备地下指挥所": "classified_underground",
    "战备工程": "classified_underground",
}

# Bare part nouns that can name a new boundary even when the canonical
# BUILDING_CATEGORIES label is not literally present.
PART_CATEGORY_HINTS: tuple[tuple[str, str], ...] = (
    ("地下车库", "地下车库"),
    ("地下汽车库", "地下车库"),
    ("汽车库", "汽车库"),
    ("车库", "地下车库"),
    ("丙类多层厂房", "丙类多层厂房"),
    ("丙类厂房", "丙类厂房"),
    ("厂房", "丙类厂房"),
    ("高层住宅", "高层住宅"),
    ("住宅", "高层住宅"),
    ("消防电梯", ""),
)

FIRE_RESISTANCE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"一、二级耐火等级|一二级耐火等级"), "一、二级"),
    (re.compile(r"一级耐火等级|耐火等级一级|一级"), "一级"),
    (re.compile(r"二级耐火等级|耐火等级二级|二级"), "二级"),
    (re.compile(r"三级耐火等级|耐火等级三级|三级"), "三级"),
)

FACILITY_TERMS: tuple[str, ...] = (
    "自动喷水灭火系统",
    "自动灭火系统",
    "七氟丙烷气体灭火系统",
    "消防电梯",
    "防烟楼梯间",
    "火灾自动报警系统",
    "机械排烟",
    "防火分区",
    "安全出口",
    "泄压口",
    "事故废水导流收集池",
    "事故收集池",
)

ANAPHORA_MARKERS: tuple[str, ...] = (
    "该建筑",
    "这类厂房",
    "上述场所",
    "上述耐火等级",
    "该场所",
    "该车库",
    "同前",
    "前述建筑",
    "前述地下室",
)

CLAUSE_CODE_RE = re.compile(r"(?:GB\s*\d{5}(?:-\d{4})?\s*)?(\d+\.\d+\.\d+)")
HEIGHT_RE = re.compile(r"(?:建筑高度|高度)?(?:大于|超过)?\s*(\d+(?:\.\d+)?)\s*(?:m|米)", re.IGNORECASE)

# 地上/地下 part-location axis used for context-boundary recomputation.
PART_LOCATION_RE = re.compile(r"(半地下|地下|地上)")

# Discourse markers that signal the speaker is moving to another part/topic.
SWITCH_DISCOURSE_RE = re.compile(r"(切换到|换到|转问|再问|再看|至于|那么|那|另一个部位|另一部位|另外一个|还有一个)")

# Doubling / multiplier intent (自喷面积加倍).
DOUBLING_RE = re.compile(
    r"加倍|翻倍|倍增|增加\s*\d+(?:\.\d+)?\s*倍|提高\s*\d+(?:\.\d+)?\s*倍|"
    r"增长\s*\d+(?:\.\d+)?\s*倍|增加1\.0倍|乘以\s*2|×\s*2|2\s*倍"
)

# Exception / condition markers that introduce or govern a semicolon sibling.
EXCEPTION_MARKER_RE = re.compile(r"除[^，。；]{0,12}外|除外|但(?:是)?|然而|可按规定|按规定增加|不适用|例外")
CONDITIONAL_RE = re.compile(r"时|若|如|设置|设有|采用")

# Topic axes used by composite decomposition to decide whether a weak
# connector (和/与/及) joins two distinct question points.
TOPIC_AXIS_TERMS: dict[str, tuple[str, ...]] = {
    "AREA_LIMIT": ("防火分区", "最大允许建筑面积", "建筑面积", "面积", "2500", "4000"),
    "SPRINKLER": ("自动喷水", "自动灭火", "喷淋", "自喷"),
    "GRADE": ("耐火等级", "一级", "二级", "三级"),
    "HEIGHT": ("建筑高度", "高度"),
    "ELEVATOR": ("消防电梯", "电梯"),
    "ELEVATOR_LOAD": ("载重量", "载重", "800"),
    "STAIR": ("防烟楼梯间", "楼梯间", "前室", "防烟设施"),
    "EXIT_DISTANCE": ("安全出口", "直线距离", "疏散距离", "距离", "60米", "60m"),
    "GARAGE": ("地下车库", "汽车库", "车库", "敞开式"),
    "FACTORY": ("丙类厂房", "丙类多层厂房", "厂房"),
    "LOCAL_FACILITY": ("事故废水导流收集池", "收集池", "高倍数泡沫", "水喷雾", "机械排烟", "防火卷帘"),
    "SECRET_FACILITY": ("七氟丙烷", "气体灭火", "泄压口", "防爆波门"),
    "ALARM": ("火灾自动报警", "消防控制室", "联动控制", "感烟探测器"),
    "TRANSIT_DETAIL": ("轨道换乘", "换乘站", "280", "30秒", "熔断"),
    "ELEVATOR_PIT": ("井底", "排水设施", "每层停靠"),
}

# Axes that only qualify another point (grade/height) and never stand alone
# as a second question point under a weak connector.
QUALIFIER_AXES: frozenset[str] = frozenset({"GRADE", "HEIGHT"})

INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DOUBLING", DOUBLING_RE),
    ("SPRINKLER", re.compile(r"自动喷水|自动灭火|喷淋|自喷")),
    ("GRADE_LIMIT", re.compile(r"耐火等级|[一二三四]级")),
    ("AREA_LIMIT", re.compile(r"防火分区|最大允许建筑面积|建筑面积|面积")),
    ("ELEVATOR_LOAD", re.compile(r"载重量|载重|800\s*kg|800千克|800")),
    ("ELEVATOR", re.compile(r"消防电梯")),
    ("STAIR", re.compile(r"防烟楼梯间|楼梯间|前室")),
    ("EXIT_DISTANCE", re.compile(r"安全出口|直线距离|疏散距离")),
    ("GARAGE", re.compile(r"地下车库|汽车库|车库")),
    ("FACTORY", re.compile(r"丙类|厂房")),
    ("LOCAL_FACILITY", re.compile(r"收集池|泡沫|排烟|防火卷帘")),
    ("SECRET_FACILITY", re.compile(r"七氟丙烷|气体灭火|泄压口")),
    ("ALARM", re.compile(r"火灾自动报警|消防控制室|联动")),
)
