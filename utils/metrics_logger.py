from datetime import datetime
from pathlib import Path

LOG_FILE = Path(r"./data")

def append_log(step_title: str, content: str):
    """将每一步实验的原始输出与关键结论追加写入 PAPER_DATA_LOG.md"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = ""
    if not LOG_FILE.exists():
        header = "# Solar-OrinNanoSuper SCI 论文实验原始数据台账\n\n"
    block = (
        f"{header}"
        f"## {step_title}\n"
        f"- 记录时间: `{timestamp}`\n\n"
        f"```text\n{content.strip()}\n```\n\n---\n\n"
    )
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(block)
    print(f"[台账已自动存档] -> {LOG_FILE} ({step_title})")

if __name__ == "__main__":
    step0_1_record = """
[Step 0.1] ThermoSolar-PV 原始数据集审计结果 (Roboflow anomalies-detection-blv72 v14)
- 原始总图数: 7,339 (train: 6,924 | valid: 400 | test: 15, 全部带 .rf. 标记)
- 文件名前缀唯一数: train 2,082 | valid 387 | test 15
- 副本数分布: train {3:1871, 6:198, 9:12, 15:1} | valid {1:375, 2:11, 3:1} | test {1:15}
- 同前缀组内框数不一致组数: train 113 | valid 6 | test 0
- 缺失标签: 0 | 空标签: train 7, valid 0, test 0
- 8类别原始框数:
  * train: {'0': 357, '1': 969, '2': 5081, '3': 2978, '4': 1844, '5': 7311, '6': 1197, '7': 108}
  * valid: {'0': 34, '1': 77, '2': 209, '3': 263, '4': 128, '5': 323, '6': 69, '7': 16}
  * test : {'1': 1, '2': 7, '3': 11, '4': 10, '5': 2} (完全缺失类别 0/6/7)
- 跨集前缀重叠(泄露风险): test∩train=5, test∩valid=1, train∩valid=47
- 类别定义: ['MultiByPassed', 'MultiDiode', 'MultiHotSpot', 'SingleByPassed', 'SingleDiode', 'SingleHotSpot', 'StringOpenCircuit', 'StringReversedPolarity']
"""
    append_log("Step 0.1 - ThermoSolar-PV 原始数据体检", step0_1_record)
