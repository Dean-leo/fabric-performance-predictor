"""全中文、简洁的 Streamlit 界面；没有真实数据时绝不输出性能预测数字。"""

from html import escape
from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fabric_predictor.artifacts import ArtifactIntegrityError, current_bundle_token  # noqa: E402
from fabric_predictor.predict import (  # noqa: E402
    InputValidationError,
    PredictionBlockedError,
    load_artifacts,
    predict_batch,
    predict_one,
)
from fabric_predictor.standards import AS_OF_DATE, STANDARD_CATALOG  # noqa: E402
from fabric_predictor.units import UnitError, convert_value, units_for_family  # noqa: E402


st.set_page_config(
    page_title="织物性能预测系统",
    page_icon="🫧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHINESE_TEMPLATE_PATH = ROOT / "data" / "raw" / "织物数据填写模板.csv"
GUIDE_PATH = ROOT / "docs" / "使用说明.md"
REAL_CONTRACT_PATH = ROOT / "config" / "dataset_profile.real.example.json"


GLOBAL_STYLE = """
<style>
    :root {
        --ink: #17324d;
        --muted: #61758a;
        --blue: #4977ff;
        --cyan: #37c7c4;
        --violet: #9a74ff;
        --glass: rgba(255, 255, 255, 0.62);
        --glass-strong: rgba(255, 255, 255, 0.82);
        --line: rgba(255, 255, 255, 0.72);
        --shadow: 0 22px 65px rgba(41, 78, 121, 0.13);
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    }

    .stApp {
        color: var(--ink);
        background:
            radial-gradient(circle at 8% 12%, rgba(74, 208, 205, 0.18), transparent 28%),
            radial-gradient(circle at 92% 4%, rgba(142, 112, 255, 0.16), transparent 26%),
            linear-gradient(145deg, #f6fbff 0%, #f5f7ff 45%, #f7fcfb 100%);
        background-attachment: fixed;
    }

    .stApp::before,
    .stApp::after {
        content: "";
        position: fixed;
        z-index: 0;
        border-radius: 50%;
        filter: blur(70px);
        pointer-events: none;
        opacity: 0.38;
    }
    .stApp::before {
        width: 260px; height: 260px; left: 25%; top: 62%;
        background: #7fdedc;
    }
    .stApp::after {
        width: 220px; height: 220px; right: 8%; top: 35%;
        background: #b69cff;
    }

    header, #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; height: 0; }
    [data-testid="stDecoration"] { display: none; }
    .block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 4rem; }

    [data-testid="stSidebar"] {
        background: rgba(247, 251, 255, 0.72);
        backdrop-filter: blur(28px) saturate(155%);
        -webkit-backdrop-filter: blur(28px) saturate(155%);
        border-right: 1px solid rgba(255, 255, 255, 0.86);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }

    .brand {
        padding: 0.75rem 0.25rem 1.4rem;
    }
    .brand-mark {
        width: 46px; height: 46px; display: grid; place-items: center;
        border-radius: 16px; color: white; font-size: 1.35rem;
        background: linear-gradient(135deg, #4c7cff, #42cfcb 62%, #9e7bff);
        box-shadow: 0 12px 28px rgba(73, 119, 255, 0.26);
        margin-bottom: 0.85rem;
    }
    .brand-title { font-size: 1.08rem; font-weight: 750; color: #18344f; letter-spacing: -0.02em; }
    .brand-subtitle { margin-top: 0.25rem; color: #718397; font-size: 0.79rem; line-height: 1.55; }

    [data-testid="stRadio"] > label { display: none; }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 0.34rem; }
    label[data-testid="stRadioOption"] {
        padding: 0.68rem 0.8rem;
        border-radius: 13px;
        transition: all 160ms ease;
    }
    label[data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.72); transform: translateX(2px); }
    label[data-testid="stRadioOption"]:has(input:checked) {
        color: #315ddc;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 9px 26px rgba(54, 92, 150, 0.11);
    }

    h1, h2, h3 { color: #17324d; letter-spacing: -0.035em; }
    h1 { font-size: 2.15rem !important; }
    h2 { font-size: 1.65rem !important; margin-top: 0.2rem !important; }
    h3 { font-size: 1.08rem !important; }
    p { color: var(--muted); }

    .page-head { margin: 0.3rem 0 1.5rem; }
    .page-kicker {
        color: #4b72e8; font-size: 0.76rem; font-weight: 750;
        letter-spacing: 0.12em; margin-bottom: 0.45rem;
    }
    .page-title { color: #17324d; font-size: 2rem; font-weight: 780; letter-spacing: -0.045em; }
    .page-desc { max-width: 720px; color: #6a7e92; line-height: 1.8; margin-top: 0.45rem; }

    .glass-card {
        height: 100%;
        padding: 1.25rem 1.3rem;
        border: 1px solid var(--line);
        border-radius: 22px;
        background: var(--glass);
        backdrop-filter: blur(22px) saturate(145%);
        -webkit-backdrop-filter: blur(22px) saturate(145%);
        box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,0.86);
    }
    .glass-card.soft { background: rgba(255,255,255,0.47); }
    .glass-icon {
        width: 40px; height: 40px; display: grid; place-items: center;
        border-radius: 14px; margin-bottom: 0.85rem; font-size: 1.05rem;
        background: rgba(255,255,255,0.86); box-shadow: 0 8px 20px rgba(53,87,126,0.10);
    }
    .glass-title { color: #18344f; font-size: 1rem; font-weight: 760; margin-bottom: 0.4rem; }
    .glass-body { color: #667b8f; font-size: 0.9rem; line-height: 1.72; }
    .glass-badge {
        display: inline-flex; margin-top: 0.8rem; padding: 0.28rem 0.58rem;
        border-radius: 999px; background: rgba(73,119,255,0.10);
        color: #466bd1; font-size: 0.72rem; font-weight: 700;
    }

    .notice {
        padding: 1rem 1.1rem; border-radius: 17px; margin: 0.8rem 0 1.2rem;
        border: 1px solid rgba(255,255,255,0.78);
        background: rgba(255,255,255,0.64);
        color: #536a80; line-height: 1.7;
        box-shadow: 0 12px 35px rgba(46,76,116,0.08);
    }
    .notice strong { color: #294b6a; }
    .notice.locked { border-left: 4px solid #8d72ef; }
    .notice.good { border-left: 4px solid #35bdb7; }

    .flow {
        display: grid; grid-template-columns: 1fr auto 1fr auto 1fr;
        align-items: center; gap: 0.8rem; margin: 1rem 0 1.5rem;
    }
    .flow-step {
        min-height: 118px; padding: 1rem; border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.78); background: rgba(255,255,255,0.56);
        box-shadow: 0 14px 34px rgba(45,75,112,0.08);
    }
    .flow-num { color: #5578dd; font-size: 0.72rem; font-weight: 800; letter-spacing: .08em; }
    .flow-title { margin-top: .35rem; color: #1f3c58; font-weight: 740; }
    .flow-text { margin-top: .32rem; color: #6d8093; font-size: .82rem; line-height: 1.55; }
    .flow-arrow { color: #9cacbc; font-size: 1.15rem; }

    div[data-testid="stForm"], [data-testid="stFileUploader"] {
        padding: 1.15rem;
        border: 1px solid rgba(255,255,255,0.82);
        border-radius: 22px;
        background: rgba(255,255,255,0.56);
        backdrop-filter: blur(20px);
        box-shadow: 0 18px 48px rgba(45,75,112,0.09);
    }
    div[data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        border-radius: 13px !important;
        border-color: rgba(105,131,160,0.18) !important;
        background: rgba(255,255,255,0.76) !important;
    }

    .stButton > button, .stDownloadButton > button {
        min-height: 2.75rem; border: 0; border-radius: 14px;
        color: white; font-weight: 720;
        background: linear-gradient(135deg, #4c79f5, #46c5c2);
        box-shadow: 0 12px 26px rgba(67,116,225,0.20);
        transition: all 160ms ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        color: white; transform: translateY(-1px);
        box-shadow: 0 16px 32px rgba(67,116,225,0.27);
    }
    .stButton > button:disabled { opacity: .48; box-shadow: none; }

    [data-testid="stMetric"] {
        border: 1px solid rgba(255,255,255,0.82); border-radius: 20px;
        background: rgba(255,255,255,0.62); padding: 1rem;
        box-shadow: 0 14px 38px rgba(46,76,116,0.08);
    }
    [data-testid="stAlert"] { border-radius: 16px; }
    [data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.82); border-radius: 16px;
        background: rgba(255,255,255,0.50); overflow: hidden;
    }

    /* 文件上传控件中文化 */
    [data-testid="stFileUploaderDropzoneInstructions"] span { display: none; }
    [data-testid="stFileUploaderDropzoneInstructions"]::before {
        content: "把数据文件拖到这里"; color: #38516a; font-weight: 700;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
    [data-testid="stFileUploaderDropzone"] button { font-size: 0; }
    [data-testid="stFileUploaderDropzone"] button::after { content: "选择文件"; font-size: .86rem; }

    .mini-footer { color: #8a9aab; font-size: .75rem; line-height: 1.6; margin-top: 1.3rem; }

    @media (max-width: 760px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .flow { grid-template-columns: 1fr; }
        .flow-arrow { transform: rotate(90deg); text-align: center; }
        .page-title { font-size: 1.65rem; }
    }
</style>
"""

st.markdown(GLOBAL_STYLE, unsafe_allow_html=True)


@st.cache_resource
def artifacts(version_token: str):
    """模型清单改变后自动刷新缓存。"""
    return load_artifacts()


def page_head(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-head">
          <div class="page-kicker">{escape(kicker)}</div>
          <div class="page-title">{escape(title)}</div>
          <div class="page-desc">{escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(icon: str, title: str, body: str, badge: str | None = None) -> None:
    badge_html = f'<div class="glass-badge">{escape(badge)}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="glass-card">
          <div class="glass-icon">{escape(icon)}</div>
          <div class="glass-title">{escape(title)}</div>
          <div class="glass-body">{escape(body)}</div>
          {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def notice(text: str, *, tone: str = "") -> None:
    st.markdown(
        f'<div class="notice {escape(tone)}">{text}</div>',
        unsafe_allow_html=True,
    )


def hero_canvas() -> None:
    """使用 Canvas 绘制轻量流体光晕；关闭动画时自动保留静态背景。"""
    st.iframe(
        """
        <!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>
        *{box-sizing:border-box}html,body{margin:0;background:transparent;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
        .hero{position:relative;height:238px;overflow:hidden;border-radius:30px;background:linear-gradient(135deg,#172d61 0%,#284f9b 45%,#167f86 100%);box-shadow:0 28px 70px rgba(30,66,116,.24)}
        canvas{position:absolute;inset:0;width:100%;height:100%}.shine{position:absolute;inset:1px;border:1px solid rgba(255,255,255,.34);border-radius:29px;box-shadow:inset 0 1px 0 rgba(255,255,255,.38);pointer-events:none}
        .copy{position:absolute;z-index:2;left:clamp(26px,5vw,58px);top:50%;transform:translateY(-50%);max-width:660px;color:white}
        .eyebrow{font-size:12px;font-weight:750;letter-spacing:.18em;opacity:.76}.title{font-size:clamp(30px,4.6vw,48px);font-weight:800;letter-spacing:-.05em;margin-top:12px}.desc{font-size:15px;line-height:1.75;max-width:580px;margin-top:11px;color:rgba(255,255,255,.80)}
        .chips{display:flex;gap:9px;flex-wrap:wrap;margin-top:18px}.chip{padding:7px 11px;border-radius:999px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.11);backdrop-filter:blur(12px);font-size:12px;color:rgba(255,255,255,.90)}
        @media(max-width:600px){.hero{height:250px;border-radius:24px}.title{font-size:30px}.desc{font-size:13px}.copy{left:25px;right:20px}.chips{margin-top:13px}}
        </style></head><body><div class="hero"><canvas id="liquid" aria-hidden="true"></canvas><div class="copy"><div class="eyebrow">织物性能 · 清晰可信</div><div class="title">从实验数据，到可解释结果</div><div class="desc">先确认单位和测试方法，再给出预测。没有真实数据时，系统宁可不显示数字，也不会制造看似准确的答案。</div><div class="chips"><span class="chip">全中文界面</span><span class="chip">单位自动换算</span><span class="chip">异常数据自动拒绝</span></div></div><div class="shine"></div></div>
        <script>
        const c=document.getElementById('liquid'),x=c.getContext('2d'),reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
        const blobs=[{px:.20,py:.25,r:.34,c:'rgba(87,209,255,.58)',s:.00022,o:0},{px:.72,py:.30,r:.38,c:'rgba(171,111,255,.46)',s:.00017,o:2.1},{px:.63,py:.82,r:.42,c:'rgba(47,239,194,.38)',s:.00019,o:4.2}];
        function size(){const d=Math.min(devicePixelRatio||1,2),r=c.getBoundingClientRect();c.width=r.width*d;c.height=r.height*d;x.setTransform(d,0,0,d,0,0)}
        function paint(t=0){const w=c.clientWidth,h=c.clientHeight;x.clearRect(0,0,w,h);x.globalCompositeOperation='screen';for(const b of blobs){const q=reduce?0:Math.sin(t*b.s+b.o),cx=w*(b.px+q*.08),cy=h*(b.py+Math.cos(t*b.s*1.3+b.o)*.11),rr=Math.max(w,h)*b.r;const g=x.createRadialGradient(cx,cy,0,cx,cy,rr);g.addColorStop(0,b.c);g.addColorStop(1,'rgba(0,0,0,0)');x.fillStyle=g;x.fillRect(0,0,w,h)}x.globalCompositeOperation='source-over';if(!reduce)requestAnimationFrame(paint)}
        size();addEventListener('resize',size);paint();
        </script></body></html>
        """,
        height=246,
        width="stretch",
    )


def friendly_error(message: object, metadata: dict) -> str:
    text = str(message)
    for field, spec in metadata.get("field_schema", {}).items():
        text = text.replace(field, spec.get("label_zh", field))
    replacements = {
        "VALID": "可用",
        "REJECTED": "已拒绝",
        "demo_only": "演示模式",
        "research_development": "研究验证中",
        "validated_for_scope": "已完成限定范围验证",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


CATEGORY_LABELS = {
    "cotton": "棉",
    "polyester": "涤纶",
    "cotton/polyester": "棉涤混纺",
    "plain": "平纹",
    "twill": "斜纹",
    "satin": "缎纹",
    "none": "无后整理",
    "softener": "柔软整理",
    "resin": "树脂整理",
}


def category_label(value: object) -> str:
    return CATEGORY_LABELS.get(str(value), str(value))


def release_label(metadata: dict) -> str:
    if metadata.get("prediction_enabled"):
        return "可进行限定范围预测"
    if metadata.get("is_demo_synthetic"):
        return "演示模式 · 暂不输出性能数字"
    return "等待数据验证"


def demo_default_sample(metadata: dict) -> dict:
    """从合成数据中选择一行位于当前训练域内的样品作为界面试用默认值。"""
    demo_path = ROOT / "data" / "demo" / "fabric_air_permeability_synthetic.csv"
    frame = pd.read_csv(demo_path)
    accepted = pd.Series(True, index=frame.index)
    for feature, limits in metadata["numeric_ranges"].items():
        accepted &= frame[feature].between(limits["min"], limits["max"])
    for feature, values in metadata["categorical_values"].items():
        accepted &= frame[feature].astype(str).isin(values)
    candidates = frame.loc[accepted, metadata["features"]]
    if candidates.empty:
        raise ValueError("没有找到位于当前演示训练范围内的预设样品。")
    return candidates.iloc[0].to_dict()


try:
    model, metadata = artifacts(current_bundle_token())
except (FileNotFoundError, ArtifactIntegrityError, ValueError, OSError) as exc:
    page_head("启动检查", "系统暂未准备好", "没有找到可校验的模型文件，系统不会加载不完整或不匹配的数据。")
    notice(f"<strong>需要重新生成模型：</strong>{escape(str(exc))}", tone="locked")
    st.code("python scripts/inspect_data.py\npython scripts/train_model.py\nstreamlit run app.py", language="bash")
    st.stop()


with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">纺</div>
          <div class="brand-title">织物性能预测</div>
          <div class="brand-subtitle">单位清楚，数据可信，结果才有意义。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "页面",
        ["首页", "单位换算", "性能预测", "数据准备", "使用说明"],
        label_visibility="collapsed",
    )
    st.markdown(
        f'<div class="mini-footer">当前状态<br><strong>{escape(release_label(metadata))}</strong></div>',
        unsafe_allow_html=True,
    )


if page == "首页":
    hero_canvas()
    st.write("")
    cols = st.columns(3)
    with cols[0]:
        card("◎", "现在就能用", "纱支、经纬密、克重、厚度和透气率单位之间的可靠换算。", "无需真实数据")
    with cols[1]:
        card("✓", "不会乱给数字", "缺单位、缺试验方法、数据矛盾或超出适用范围时，直接说明原因。", "默认严格")
    with cols[2]:
        card("→", "真实数据接入后", "给出透气率估计、适用范围提示、主要影响因素和批量结果文件。", "结果可追溯")

    st.write("")
    if metadata.get("prediction_enabled"):
        notice("<strong>系统已准备好：</strong>可以进入“性能预测”填写单个样品，或上传批量数据。", tone="good")
    else:
        notice(
            "<strong>当前是演示模式：</strong>网站功能已经可以使用，但仓库里只有合成数据。"
            "为了避免把演示值误当成真实织物性能，预测数字暂时关闭。先使用“单位换算”，"
            "或到“数据准备”下载中文模板。",
            tone="locked",
        )

    page_head("使用路径", "三步得到可靠结果", "不需要理解模型代码，只需要把实验记录按模板整理完整。")
    st.markdown(
        """
        <div class="flow">
          <div class="flow-step"><div class="flow-num">第一步</div><div class="flow-title">整理实验数据</div><div class="flow-text">填写样品、纤维组成、纱线、结构、整理工艺和实测透气率。</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-step"><div class="flow-num">第二步</div><div class="flow-title">确认单位与方法</div><div class="flow-text">选择真实单位，并补齐压差、面积、调湿和测试标准。</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-step"><div class="flow-num">第三步</div><div class="flow-title">查看预测与解释</div><div class="flow-text">系统给出估计值、范围提示、影响因素和异常行原因。</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


elif page == "单位换算":
    page_head("立即可用", "单位换算", "只做有明确定义的量纲换算，不把不同测试方法的结果强行变成可比数据。")
    family_labels = {
        "yarn_linear_density": "纱线线密度（纱支）",
        "thread_density": "经密或纬密",
        "mass_per_area": "单位面积质量（克重）",
        "length": "厚度或长度",
        "air_permeability": "透气率",
        "percentage": "百分比",
        "temperature": "温度",
        "time": "时间",
    }
    family = st.selectbox("要换算的内容", list(family_labels), format_func=lambda key: family_labels[key])
    supported = units_for_family(family)
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        value = st.number_input("原始数值", value=None, placeholder="请输入实验记录中的数值")
    with c2:
        source_unit = st.selectbox("原单位", supported)
    with c3:
        target_unit = st.selectbox("换算为", supported, index=min(1, len(supported) - 1))

    if st.button("开始换算", type="primary", width="stretch"):
        if value is None:
            notice("<strong>还差一步：</strong>请先输入原始数值。", tone="locked")
        else:
            try:
                converted = convert_value(value, source_unit, target_unit)
            except UnitError as exc:
                notice(f"<strong>无法换算：</strong>{escape(str(exc))}", tone="locked")
            else:
                st.markdown(
                    f"""
                    <div class="glass-card" style="margin-top:1rem;text-align:center;padding:1.6rem">
                      <div style="font-size:.78rem;color:#7890a5">换算结果</div>
                      <div style="font-size:2rem;font-weight:800;color:#244b74;margin:.35rem 0">{value:g} {escape(source_unit)} = {converted:.10g} {escape(target_unit)}</div>
                      <div class="glass-body">数值表示已经改变，但试验条件没有改变。</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    notice(
        "<strong>特别提醒：</strong>“20 支”不是完整单位。必须说明是 tex、dtex、den、Nm，"
        "还是英制棉纱支 Ne；否则系统不会猜。"
    )


elif page == "性能预测":
    page_head("核心功能", "性能预测", "输入织物参数后，系统先检查数据是否可信，再决定是否给出结果。")

    if not metadata.get("prediction_enabled"):
        notice(
            "<strong>暂未开放真实性能数字：</strong>当前模型只使用了合成数据。"
            "这不是网站故障，而是为了防止演示数字被误当成检测结果。",
            tone="locked",
        )
        cols = st.columns(3)
        with cols[0]:
            card("—", "预测透气率", "接入真实实验数据后显示，并保留原始测试单位。")
        with cols[1]:
            card("—", "是否可靠", "显示样品是否落在训练范围内，以及被拒绝的具体原因。")
        with cols[2]:
            card("—", "主要影响因素", "显示哪些输入对本次模型估计影响较大，但不冒充因果结论。")
        st.write("")
        d1, d2 = st.columns(2)
        with d1:
            if CHINESE_TEMPLATE_PATH.exists():
                st.download_button(
                    "下载中文数据模板",
                    CHINESE_TEMPLATE_PATH.read_bytes(),
                    "织物数据填写模板.csv",
                    "text/csv",
                    width="stretch",
                )
        with d2:
            if GUIDE_PATH.exists():
                st.download_button(
                    "下载使用说明",
                    GUIDE_PATH.read_bytes(),
                    "织物性能预测系统使用说明.md",
                    "text/markdown",
                    width="stretch",
                )

        if metadata.get("is_demo_synthetic"):
            st.write("")
            page_head(
                "可以马上试",
                "合成样品演示",
                "下面已经放入一组演示参数。你可以直接修改，再看看系统如何检查输入并展示结果。",
            )
            notice(
                "<strong>先说明：</strong>这里输出的是合成模型的程序演示值，只用于体验软件流程，"
                "不代表任何真实织物，也不能用于实验报告。",
                tone="locked",
            )
            try:
                preset = demo_default_sample(metadata)
            except (OSError, ValueError, KeyError) as exc:
                notice(f"<strong>演示样品无法载入：</strong>{escape(str(exc))}", tone="locked")
            else:
                with st.form("demo_experience"):
                    demo_sample: dict = {}

                    st.markdown("#### 一、纤维与纱线")
                    row = st.columns(3)
                    category_values = metadata["categorical_values"]["fiber_type"]
                    with row[0]:
                        demo_sample["fiber_type"] = st.selectbox(
                            "纤维种类",
                            category_values,
                            index=category_values.index(str(preset["fiber_type"])),
                            format_func=category_label,
                            key="demo_fiber_type",
                        )
                    with row[1]:
                        demo_sample["cotton_ratio"] = st.number_input(
                            "棉纤维比例（%）",
                            value=float(preset["cotton_ratio"]),
                            step=0.1,
                            key="demo_cotton_ratio",
                        )
                    with row[2]:
                        demo_sample["polyester_ratio"] = st.number_input(
                            "涤纶比例（%）",
                            value=float(preset["polyester_ratio"]),
                            step=0.1,
                            key="demo_polyester_ratio",
                        )
                    row = st.columns(2)
                    with row[0]:
                        demo_sample["warp_yarn_linear_density"] = st.number_input(
                            "经纱线密度（tex）",
                            value=float(preset["warp_yarn_linear_density"]),
                            step=0.1,
                            key="demo_warp_yarn",
                        )
                    with row[1]:
                        demo_sample["weft_yarn_linear_density"] = st.number_input(
                            "纬纱线密度（tex）",
                            value=float(preset["weft_yarn_linear_density"]),
                            step=0.1,
                            key="demo_weft_yarn",
                        )

                    st.markdown("#### 二、织物结构")
                    row = st.columns(3)
                    weave_values = metadata["categorical_values"]["weave_type"]
                    with row[0]:
                        demo_sample["weave_type"] = st.selectbox(
                            "织物组织",
                            weave_values,
                            index=weave_values.index(str(preset["weave_type"])),
                            format_func=category_label,
                            key="demo_weave_type",
                        )
                    with row[1]:
                        demo_sample["warp_density"] = st.number_input(
                            "经密（根/10厘米）",
                            value=float(preset["warp_density"]),
                            step=1.0,
                            key="demo_warp_density",
                        )
                    with row[2]:
                        demo_sample["weft_density"] = st.number_input(
                            "纬密（根/10厘米）",
                            value=float(preset["weft_density"]),
                            step=1.0,
                            key="demo_weft_density",
                        )
                    row = st.columns(3)
                    with row[0]:
                        demo_sample["fabric_weight"] = st.number_input(
                            "单位面积质量（克/平方米）",
                            value=float(preset["fabric_weight"]),
                            step=0.1,
                            key="demo_fabric_weight",
                        )
                    with row[1]:
                        demo_sample["thickness"] = st.number_input(
                            "厚度（毫米）",
                            value=float(preset["thickness"]),
                            step=0.001,
                            format="%.3f",
                            key="demo_thickness",
                        )
                    with row[2]:
                        demo_sample["porosity"] = st.number_input(
                            "孔隙率（%）",
                            value=float(preset["porosity"]),
                            step=0.1,
                            key="demo_porosity",
                        )

                    st.markdown("#### 三、后整理")
                    row = st.columns(3)
                    finish_values = metadata["categorical_values"]["finishing_type"]
                    with row[0]:
                        demo_sample["finishing_type"] = st.selectbox(
                            "后整理方式",
                            finish_values,
                            index=finish_values.index(str(preset["finishing_type"])),
                            format_func=category_label,
                            key="demo_finish_type",
                        )
                    with row[1]:
                        demo_sample["finishing_temperature"] = st.number_input(
                            "整理温度（摄氏度）",
                            value=float(preset["finishing_temperature"]),
                            step=1.0,
                            key="demo_temperature",
                        )
                    with row[2]:
                        demo_sample["finishing_time"] = st.number_input(
                            "整理时间（分钟）",
                            value=float(preset["finishing_time"]),
                            step=0.1,
                            key="demo_time",
                        )

                    demo_submitted = st.form_submit_button(
                        "生成合成演示结果",
                        type="primary",
                        width="stretch",
                    )

                if demo_submitted:
                    demo_units = {
                        feature: metadata["canonical_units"][feature]
                        for feature in metadata["numeric_features"]
                    }
                    try:
                        demo_value, demo_messages = predict_one(
                            demo_sample,
                            model,
                            metadata,
                            input_units=demo_units,
                            output_unit=metadata["target_unit"],
                            strict_domain=True,
                            allow_unreleased=True,
                        )
                    except (InputValidationError, PredictionBlockedError, UnitError) as exc:
                        notice(
                            f"<strong>这组输入没有通过检查：</strong>{escape(friendly_error(exc, metadata))}",
                            tone="locked",
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="glass-card" style="margin-top:1rem;text-align:center;padding:1.7rem;border:1px solid rgba(157,121,255,.34)">
                              <div style="font-size:.78rem;color:#8269d5;font-weight:750">合成演示结果 · 不是真实实验值</div>
                              <div style="font-size:2.1rem;font-weight:820;color:#3d4476;margin:.4rem 0">{demo_value:.2f} {escape(metadata['target_unit'])}</div>
                              <div class="glass-body">它只说明填写、单位检查、模型调用和结果展示流程能够运行。</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        for message in demo_messages:
                            st.warning(friendly_error(message, metadata))
    else:
        single_tab, batch_tab = st.tabs(["单个样品", "批量文件"])
        output_units = units_for_family("air_permeability")

        with single_tab:
            output_unit = st.selectbox(
                "结果单位",
                output_units,
                index=output_units.index(metadata["target_unit"]),
            )
            with st.form("single_prediction"):
                sample: dict = {}
                input_units: dict[str, str] = {}
                for feature in metadata["features"]:
                    spec = metadata["field_schema"][feature]
                    if feature in metadata["numeric_features"]:
                        left, right = st.columns([3, 1])
                        limits = metadata["numeric_ranges"][feature]
                        with left:
                            sample[feature] = st.number_input(
                                spec["label_zh"],
                                value=None,
                                placeholder=f"可用范围 {limits['min']:.4g} 至 {limits['max']:.4g}",
                                key=f"value_{feature}",
                            )
                        options = units_for_family(spec["quantity"])
                        with right:
                            input_units[feature] = st.selectbox(
                                f"{spec['label_zh']}单位",
                                options,
                                index=options.index(spec["canonical_unit"]),
                                key=f"unit_{feature}",
                                label_visibility="collapsed",
                            )
                    else:
                        sample[feature] = st.selectbox(
                            spec["label_zh"],
                            metadata["categorical_values"][feature],
                            index=None,
                            placeholder="请选择",
                            format_func=category_label,
                            key=f"category_{feature}",
                        )
                submitted = st.form_submit_button("检查并预测", type="primary", width="stretch")
            if submitted:
                try:
                    prediction, messages = predict_one(
                        sample,
                        model,
                        metadata,
                        input_units=input_units,
                        output_unit=output_unit,
                        strict_domain=True,
                    )
                except (InputValidationError, PredictionBlockedError, UnitError) as exc:
                    notice(f"<strong>没有生成结果：</strong>{escape(friendly_error(exc, metadata))}", tone="locked")
                else:
                    st.metric(f"透气率估计（{output_unit}）", f"{prediction:.2f}")
                    notice("<strong>结果说明：</strong>这是模型估计，不是实验检测值或质量认证。", tone="good")
                    for message in messages:
                        st.warning(friendly_error(message, metadata))

        with batch_tab:
            template = pd.DataFrame(columns=metadata["features"])
            st.download_button(
                "下载批量预测空白模板",
                template.to_csv(index=False).encode("utf-8-sig"),
                "批量预测模板.csv",
                "text/csv",
            )
            uploaded = st.file_uploader("上传表格文件", type=["csv", "xlsx"])
            if uploaded:
                try:
                    incoming = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
                except Exception as exc:
                    notice(f"<strong>文件读取失败：</strong>{escape(str(exc))}", tone="locked")
                else:
                    st.caption(f"已读取 {len(incoming)} 行。请按原始记录确认每一列的单位。")
                    unit_map: dict[str, str] = {}
                    with st.expander("确认各列单位", expanded=True):
                        for feature in metadata["numeric_features"]:
                            spec = metadata["field_schema"][feature]
                            options = units_for_family(spec["quantity"])
                            unit_map[feature] = st.selectbox(
                                spec["label_zh"],
                                options,
                                index=options.index(spec["canonical_unit"]),
                                key=f"batch_unit_{feature}",
                            )
                    output_unit = st.selectbox("输出单位", output_units, index=output_units.index(metadata["target_unit"]), key="batch_output")
                    confirmed = st.checkbox("我已对照原始记录确认以上单位")
                    if st.button("检查并生成批量结果", disabled=not confirmed, type="primary"):
                        try:
                            result, messages = predict_batch(
                                incoming,
                                model,
                                metadata,
                                input_units=unit_map,
                                output_unit=output_unit,
                                strict_domain=True,
                            )
                        except (ValueError, PredictionBlockedError, UnitError) as exc:
                            notice(f"<strong>无法预测：</strong>{escape(friendly_error(exc, metadata))}", tone="locked")
                        else:
                            status_col = "prediction_status"
                            valid = int((result[status_col] == "VALID").sum())
                            rejected = len(result) - valid
                            notice(f"<strong>处理完成：</strong>可用 {valid} 行，拒绝 {rejected} 行。被拒绝的行不会产生数字。", tone="good")
                            display = result.copy()
                            display[status_col] = display[status_col].map({"VALID": "可用", "REJECTED": "已拒绝"})
                            display["prediction_error"] = display["prediction_error"].map(lambda text: friendly_error(text, metadata))
                            display = display.rename(columns={
                                f"predicted_{metadata['target']}": "预测透气率",
                                f"predicted_{metadata['target']}_unit": "结果单位",
                                "prediction_status": "处理状态",
                                "prediction_error": "说明",
                            })
                            st.dataframe(display, hide_index=True, width="stretch")
                            buffer = BytesIO()
                            display.to_excel(buffer, index=False)
                            st.download_button("下载结果文件", buffer.getvalue(), "织物预测结果.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


elif page == "数据准备":
    page_head("开始之前", "应该填写什么数据", "下载中文模板，按实验记录填写。没有测过的内容不要凭感觉补数字。")
    d1, d2 = st.columns(2)
    with d1:
        if CHINESE_TEMPLATE_PATH.exists():
            st.download_button(
                "下载中文数据模板",
                CHINESE_TEMPLATE_PATH.read_bytes(),
                "织物数据填写模板.csv",
                "text/csv",
                width="stretch",
            )
    with d2:
        if GUIDE_PATH.exists():
            st.download_button(
                "下载完整使用说明",
                GUIDE_PATH.read_bytes(),
                "织物性能预测系统使用说明.md",
                "text/markdown",
                width="stretch",
            )

    st.write("")
    groups = [
        ("一、样品信息", "样品编号、实验批次", "用于区分样品，并避免同一批次同时进入训练和测试。"),
        ("二、纤维组成", "纤维种类、棉比例、涤纶比例", "比例使用百分数，当前二元棉涤数据合计应为 100%。"),
        ("三、纱线参数", "经纱线密度、纬纱线密度", "必须注明 tex、dtex、den、Nm 或 Ne，不能只写“支”。"),
        ("四、织物结构", "织物组织、经密、纬密、克重、厚度、孔隙率", "经纬密、克重和厚度都要保留原始单位；厚度还要记录测试压力。"),
        ("五、整理工艺", "后整理方式、整理温度、整理时间", "如没有整理，也要明确填写“无后整理”，不要留空。"),
        ("六、实测目标", "透气率", "必须来自真实测试，同时记录标准、压差、试验面积、调湿、仪器和重复规则。"),
    ]
    for title, fields, note_text in groups:
        with st.expander(title):
            st.markdown(f"**需要填写：** {fields}")
            st.write(note_text)

    page_head("得到什么", "系统会给出的结果", "真实性能模型通过数据门禁后，页面会提供以下四类信息。")
    cols = st.columns(4)
    for col, item in zip(
        cols,
        [
            ("数", "透气率估计", "保留选择的单位"),
            ("界", "范围判断", "是否超出适用域"),
            ("因", "影响因素", "模型关联而非因果"),
            ("表", "批量文件", "逐行说明成功或拒绝"),
        ],
    ):
        with col:
            card(*item)

    with st.expander("查看已核验的主要标准"):
        priority = ["GB/T 5453-1997", "GB/T 5453-2025", "ISO 9237:1995", "ISO 1144:2016", "GB/T 29256.5-2012"]
        st.caption(f"状态核验日期：{AS_OF_DATE.isoformat()}。正式试验仍需使用实验室实际采用的标准文本。")
        for identifier in priority:
            record = STANDARD_CATALOG[identifier]
            st.markdown(f"- [{record.identifier} · {record.title_zh}]({record.official_url})：{record.status_zh}")

    with st.expander("进阶：实验信息文件"):
        st.write("当你准备好真实数据后，还需要填写测试标准、压差、面积、仪器和实验室等信息。模板中的空值必须按真实记录补齐。")
        if REAL_CONTRACT_PATH.exists():
            st.download_button(
                "下载实验信息模板",
                REAL_CONTRACT_PATH.read_bytes(),
                "真实实验信息模板.json",
                "application/json",
            )


else:
    page_head("给第一次使用的人", "使用说明", "不需要懂代码。按照下面四步操作，就能判断当前数据能否用于预测。")
    st.markdown(
        """
        <div class="flow">
          <div class="flow-step"><div class="flow-num">01</div><div class="flow-title">下载模板</div><div class="flow-text">到“数据准备”下载中文表格模板。</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-step"><div class="flow-num">02</div><div class="flow-title">照实验记录填写</div><div class="flow-text">一行代表一个样品，不猜单位，不补假数字。</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-step"><div class="flow-num">03</div><div class="flow-title">补齐测试条件</div><div class="flow-text">记录标准、压差、面积、调湿、仪器和批次。</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    with cols[0]:
        card("✓", "什么情况下可以相信", "输入单位明确、测试方法一致、样品在训练范围内，并且模型通过独立批次验证。", "仍不能代替实验")
    with cols[1]:
        card("!", "什么情况下不要相信", "单位不清、不同方法混用、未知材料、超出训练范围，或只有合成演示数据。", "系统会主动拒绝")

    notice(
        "<strong>当前能看到什么效果？</strong>首页、单位换算和中文数据模板已经可以直接使用。"
        "当真实实验数据准备完成并重新训练后，“性能预测”页面会自动出现填写表单和批量上传入口。",
        tone="good",
    )
    if GUIDE_PATH.exists():
        st.download_button(
            "下载完整使用说明",
            GUIDE_PATH.read_bytes(),
            "织物性能预测系统使用说明.md",
            "text/markdown",
            width="stretch",
        )
