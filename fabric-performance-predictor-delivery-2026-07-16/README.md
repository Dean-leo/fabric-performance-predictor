# 织物透气率数据契约、单位换算与预测系统

> 第一次使用可直接阅读 [`docs/使用说明.md`](docs/使用说明.md)，或在网站的“数据准备”页面下载中文填写模板。

这是一个面向纺织工程的严格数据管道和回归建模系统。它先核对数据来源、测试方法和每列单位，然后才允许训练或预测；遇到未知单位、缺失协议、物理矛盾或超出已验证适用域时默认拒绝，不用“经验数”补空。

> **当前仓库只有人为公式生成的合成演示数据，发布状态为 `demo_only`。正式单样品预测、批量预测和命令行预测保持禁用；网页只提供一个醒目标注的合成样品体验区，帮助检查填写和交互流程。演示值不是行业标准、真实材料性能或质量放行依据。**

## 系统现在保证什么

- 数据契约必须明确标准号、实验条件、仪器/实验室、重复测量与汇总规则，以及每个数值列的原始单位。
- 只做同物理量之间的白名单单位换算；系统不根据数值大小猜测“纱支”或透气率单位。
- 训练前拦截无法解析的数值、非有限值、物理越界、棉/涤比例不闭合、目标泄漏、重复样品号和真实数据批次不足。
- 按 `batch_id` 隔离训练批次和测试批次，交叉验证必须与均值 `DummyRegressor` 比较。
- 单样品和批量预测共用同一套严格验证：缺值、未知类别、物理矛盾或训练域外输入不返回数字。
- 模型、元数据和当前版本清单用 `artifact_id` 和 SHA-256 绑定；文件缺失或哈希不一致时拒绝加载。

## 行业标准与边界

标准状态核验日为 **2026-07-16**。完整官方链接、单位推导和方法边界见 [`reports/standards_and_units.md`](reports/standards_and_units.md)。

| 用途 | 已核实标准 | 本系统的处理 |
|---|---|---|
| 织物透气性 | [GB/T 5453-1997](https://std.samr.gov.cn/gb/search/gbDetailed?id=71F772D7A651D3A7E05397BE0A0AB82A) 当前现行；[GB/T 5453-2025](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=73855D2642D3789B64A3CF90E7C56E6C) 将于 2027-03-01 实施；国际方法另有 [ISO 9237:1995](https://www.iso.org/standard/16869.html) 和 [ASTM D737-18(2023)](https://store.astm.org/d0737-18r23.html) | 契约必须记录实验实际采用的版本、压差、试验面积、气流方向、调湿、仪器和重复汇总规则 |
| 纱线线密度 | [ISO 1144:2016](https://www.iso.org/standard/70774.html)、[GB/T 4743-2009](https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?hcno=E8B8B439FA771C555A8ADF686266EDD6)、[GB/T 29256.5-2012](https://std.samr.gov.cn/gb/search/gbDetailed?id=71F772D7EC49D3A7E05397BE0A0AB82A)、[GB/T 8693-2008](https://std.samr.gov.cn/gb/search/gbDetailed?id=71F772D77B79D3A7E05397BE0A0AB82A)、[FZ/T 01036-2014](https://std.samr.gov.cn/hb/search/stdHBDetailed?id=8B1827F22B66BB19E05397BE0A0AB44A) | “20 支”未声明 `tex / dtex / den / Nm / Ne` 时拒绝导入；拆自织物、卷装纱、标示制度和约整换算表用途不同，不能互相冒充实测方法 |
| 经纬密、单位面积质量、厚度和调湿 | ISO 7211-2、ISO 3801、ISO 5084、ISO 139 及对应现行 GB/T 方法 | 单位一致不等于方法可比；例如厚度还必须保留测量压力 |

这些是**试验/表达方法标准**，不是所有织物共用的一个“合格透气率”。不同产品、材料、用途和试验协议不能共用一个通用目标区间。本仓库因此不内置所谓“行业正常值”，也不从网页摘抄未核实的压差或面积作为默认实验参数。

### 规范单位

| 物理量 | 模型内部单位 | 安全支持的输入单位 |
|---|---|---|
| 纱线线密度 | `tex` | `tex`、`dtex`、`den`、`Nm`、`Ne (cotton, 840 yd/lb)` |
| 经密/纬密 | `threads/10 cm` | `threads/10 cm`、`threads/cm`、`threads/in` |
| 单位面积质量 | `g/m²` | `g/m²`、`kg/m²`、`oz/yd²` |
| 厚度 | `mm` | `mm`、`µm`、`cm`、`in`、`mil` |
| 透气率 | `mm/s` | `mm/s`、`L/(m²·s)`、`cm³/(cm²·s)`、`ft³/(ft²·min)`、`m³/(m²·s)`、`m³/(m²·min)` |

单位换算只改变数值表示，不能把不同压差、试验面积或方法版本的结果“折算”为可比数据。

## 快速启动演示系统

要求 Python 3.11 或 3.12，无需 GPU。在项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python scripts/generate_demo_data.py
python scripts/inspect_data.py
python scripts/train_model.py
pytest -q
streamlit run app.py
```

打开 `http://localhost:8501`。当前 `demo_only` 页面会显示系统状态、单位换算、中文模板和合成样品体验；正式单样品预测和批量预测仍然禁用。

## 发布为公开网站

项目已经包含 Streamlit Community Cloud 所需的入口文件、依赖、模型演示包和云端配置。最简单的发布方式是先上传到 GitHub，再让 Streamlit Community Cloud 从仓库自动部署：

1. 在 GitHub 新建一个公开空仓库，不要再次添加 README、许可证或 `.gitignore`。
2. 将本项目推送到仓库。
3. 登录 [Streamlit Community Cloud](https://share.streamlit.io)，选择该仓库、`main` 分支和入口文件 `app.py`。
4. 高级设置选择 Python 3.12，不需要填写任何密钥，然后点击部署。

完整的中文逐步操作、命令和更新方法见 [`docs/发布网站.md`](docs/发布网站.md)。公开版本只包含合成演示数据；请勿把真实客户数据、实验原始数据、密码或密钥提交到公开仓库。

演示模型训练后，以下命令只会列出发布阻断原因，不会生成一个看似真实的数字：

```bash
python scripts/run_prediction.py
```

## 接入真实实验数据

1. 从中文空白模板 `data/raw/织物数据填写模板.csv` 复制一份新文件，再录入或导出真实数据；不要在模板中填演示值。保留原始表格及其实验报告，把数据文件放入 `data/raw/`，并在 `src/fabric_predictor/config.py` 中把 `DATA_PATH` 指向该文件。
2. 以 `config/dataset_profile.real.example.json` 为模板填写 `config/dataset_profile.json`。模板中的 `null` 是故意设置的阻断位，不是可用默认值。
3. 对每个数值列填写 `column_units`；对透气率填写实际标准版本、压差、面积、调湿、样品状态、气流方向、测试面、仪器、校准、实验室、报告号、重复测量和汇总规则。
4. 对纱线、经纬密、单位面积质量、厚度和孔隙率分别填写测量来源和方法。厚度必须记录压力；孔隙率必须记录定义与计算/测量方法。
5. 运行 `python scripts/inspect_data.py`。任何合同字段、单位或数据门禁失败时，先回查实验记录，不要靠删行、中位数填充或改单位绕过。
6. 通过检查后运行 `python scripts/train_model.py`。只有真实实验数据、允许的发布状态且分组交叉验证优于均值基线时，`prediction_enabled` 才会为 `true`。
7. `research_development` 只代表可在已声明的研究范围内进行受限估计。要声明 `validated_for_scope`，还必须保留独立外部验证的数据、协议和结果。

### 真实模型的命令行预测

只有发布门禁通过后才可执行：

```bash
python scripts/run_prediction.py \
  --sample sample.json \
  --units sample_units.json \
  --output-unit 'mm/s'
```

- `sample.json` 必须包含模型元数据声明的全部输入字段，不存在训练中位数或“第一个类别”默认值。
- `sample_units.json` 必须为每个数值输入字段声明单位。
- 默认严格适用域检查；未知类别、缺值、非数值、物理越界或超训练范围时命令返回错误，不输出估计值。
- 输出中使用 `estimate` 而不是“检测值”；模型估计不能代替标准实验。

## 目录与可追溯产物

```text
app.py                              中文 Streamlit 网页
config/dataset_profile.json         当前数据契约
config/dataset_profile.real.example.json
                                    真实数据契约模板（需完整填写）
data/demo/                          合成演示数据
data/raw/                           真实原始数据（建议只读保留）
data/raw/织物数据填写模板.csv        面向使用者的全中文空白模板
data/raw/fabric_data_template.csv   面向代码接口的英文列名模板
data/processed/data_split.csv       样品分组与数据哈希记录
models/current_bundle.json          当前原子发布清单
models/bundles/<artifact_id>/       带哈希的版本化模型与元数据
reports/standards_and_units.md      官方标准、单位与方法边界调研
reports/                            质量、模型、误差与图表报告
src/fabric_predictor/               单位、数据契约、训练与预测核心代码
tests/                              pytest 自动化测试
```

## 常见阻断信息

- `release_status=demo_only`：这是正常安全行为，不是网站故障；当前数据没有真实标准试验来源。
- “数据契约未通过”：查看错误中的 JSON 字段路径；模板中的 `null`、“待定”或“未知”都不会通过。
- “单位错误”：只使用白名单中的明确单位；不要把“支”当作完整单位。
- “超出训练域”：可能是单位错、录入错或新材料不在适用范围；系统默认拒绝，不做无证据外推。
- “未见类别”：纺织术语需要与训练数据语义完全一致；未知类别被拒绝，不再是“继续预测但警告”。
- “模型清单/哈希不匹配”：重新运行训练；系统不回退到可能与元数据不匹配的旧模型。
- 网页端口被占用：使用 `streamlit run app.py --server.port 8502`。

## 研究局限

- 单位换算可以精确，测试方法的可比性不能凭单位推断。
- 当前数据不包含真实仪器误差、实验室偏差、批次漂移或材料机理，因此不存在可科学发布的性能预测器。
- MAE、RMSE、R² 和特征重要性只在明确的数据、划分和协议下有意义；合成数据指标不能解释为真实精度。
- 置换重要性表示预测关联，不是因果机理。
- 即使未来模型通过门禁，也只能在已声明的材料和试验协议范围内使用，不代替标准实验、产品认证或质量放行。
