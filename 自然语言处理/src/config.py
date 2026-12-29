"""Central configuration for the Lightweight Chinese Medical Intent Triage Assistant."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SAVED_MODELS_DIR = ROOT_DIR / "saved_models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = ROOT_DIR / "figures"
DELIVERABLES_DIR = ROOT_DIR / "deliverables"
CACHE_DIR = OUTPUTS_DIR / ".cache"

for _d in [SAVED_MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR, DELIVERABLES_DIR, CACHE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

JIEBA_CACHE_FILE = str(CACHE_DIR / "jieba.cache")
HF_CACHE_DIR = str(CACHE_DIR / "hf")
DEFAULT_SEED = 42

INTENT_LABELS = [
    "病情诊断",
    "病因分析",
    "治疗方案",
    "就医建议",
    "指标解读",
    "疾病表述",
    "后果表述",
    "注意事项",
    "功效作用",
    "医疗费用",
    "其他",
]

LABEL2ID = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(INTENT_LABELS)}

# Friendly triage routing metadata used by the live Web Demo UI & reports
INTENT_GUIDE = {
    "病情诊断": {
        "module": "智能症状自查与初诊分诊",
        "color": "#2563EB",
        "desc": "用户描述身体异常症状，询问可能患有什么疾病或是否正常。",
        "action": "建议引导用户补充症状持续时间与伴随表现，推荐相应门诊科室；如含高热/胸痛等急症词则触发急诊提醒。",
    },
    "病因分析": {
        "module": "医学科普 · 病因与诱因解析",
        "color": "#0D9488",
        "desc": "用户已知具体疾病或异常，想了解背后的发病原因和诱因。",
        "action": "自动关联权威医学百科的“病因机制”板块，帮助患者识别生活诱因与高危因素。",
    },
    "治疗方案": {
        "module": "临床治疗路径与康复指导",
        "color": "#1D4ED8",
        "desc": "用户询问疾病或症状应该怎么治疗、吃什么药或是否需要手术。",
        "action": "推送规范诊疗指南摘要与常用治疗方式，并提示“具体处方用药请遵医嘱”。",
    },
    "就医建议": {
        "module": "医院推荐与挂号科室导诊",
        "color": "#D97706",
        "desc": "用户询问应该挂哪个科室、哪家医院擅长或需要做什么检查。",
        "action": "对接医院专科排班库与地理位置服务，快速推荐对口科室及挂号预约入口。",
    },
    "指标解读": {
        "module": "化验单与体检指标智能解读",
        "color": "#7C3AED",
        "desc": "用户给出具体检查数值或化验结果，询问是否偏高/偏低或含义。",
        "action": "匹配标准临床参考值区间库，标出异常项可能提示的方向，并建议携带报告复诊。",
    },
    "疾病表述": {
        "module": "权威疾病百科与病程科普",
        "color": "#0284C7",
        "desc": "用户查询某种疾病的典型症状、恢复周期或是否能自愈。",
        "action": "展示结构化疾病知识卡片（典型症状、传播途径、常见病程与自愈条件）。",
    },
    "后果表述": {
        "module": "健康风险与并发症预警",
        "color": "#DC2626",
        "desc": "用户担忧某种疾病、用药或行为是否会带来危害、后遗症或妊娠风险。",
        "action": "输出客观的风险等级提示与预防建议，对孕期/儿童高敏人群重点预警。",
    },
    "注意事项": {
        "module": "用药禁忌与日常饮食护理",
        "color": "#059669",
        "desc": "用户询问生病、服药、孕期或术后能否吃某食物或进行某项活动。",
        "action": "直连饮食禁忌与药物相互作用库，明确给出“可/慎/忌”操作建议。",
    },
    "功效作用": {
        "module": "药品说明书与药效查询",
        "color": "#4F46E5",
        "desc": "用户询问某款药品、保健品或医疗器械的功能主治与副作用。",
        "action": "展示国家药监局备案药品说明书摘要（适应症、用法用量、常见不良反应）。",
    },
    "医疗费用": {
        "module": "诊疗价格参考与医保查询",
        "color": "#EA580C",
        "desc": "用户咨询检查项目、手术或治疗的费用范围及医保报销情况。",
        "action": "展示不同等级医院参考价格区间，并引导查询当地医保报销政策。",
    },
    "其他": {
        "module": "通用健康问答 / 人工客服兜底",
        "color": "#64748B",
        "desc": "不属于上述 10 类明确意图的泛健康咨询、日常常识或模糊提问。",
        "action": "转入通用健康知识库检索或触发澄清引导（如“您是想问治疗方法还是医院推荐？”）。",
    },
}
