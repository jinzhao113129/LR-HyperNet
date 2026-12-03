"""按已确认的实验与写作要求更新同一篇实验进展的本地镜像。"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
daily = ROOT / '2026-11-26.md'
combined = ROOT.parent / '实验进展_每日更新.md'
old = daily.read_text(encoding='utf-8')
backup = ROOT / '备份' / '2026-11-26_新增三项快测前.md'
backup.parent.mkdir(exist_ok=True)
if not backup.exists():
    backup.write_text(old, encoding='utf-8')
notes = (ROOT / '11月26日新增快测与论文笔记_同步稿.md').read_text(encoding='utf-8')
notes = notes.split('\n', 1)[1].strip()
notes = re.sub(r'### [一二三四五]、', '### ', notes)
text = re.sub(r'### 下一项：简化全局token读出\n.*?(?=### 全量提前Stage-2结果)',
              notes + '\n\n', old, flags=re.S)
text = text.replace('朋友已完成全量三窗特征提取', '全量三窗特征提取已完成')
text = text.replace('### 全量现场配方核对', '### 全量训练配置核对')
text = text.replace('已收到朋友实际配方回收JSON。确认', '核对训练配置与checkpoint后，确认')
text = text.replace('本地快测与全量交付包的四份模型文件SHA完全一致。',
                    '快测与全量使用的四份模型文件SHA一致。')
text = text.replace('朋友与HPC旧全量测试集101类记录数完全一致',
                    '当前与历史全量测试集的101类记录数完全一致')
text = re.sub(r'朋友现场train_ddp.py.*?(?=\n\n)',
              '训练、配置及预处理入口与本地快照存在版本差异，仍需逐项核对；'
              '现有证据不足以把全量成绩差距归因于数据增强。本轮不新增基础对照训练。', text)
text = re.sub(r'截至13:33，.*?(?=\n\n)',
              '截至最后一次核对（13:33），已完成20轮，第21轮训练约92%；'
              '最好测试准确率52.784%（第19轮），第20轮51.820%。'
              '当次训练尚未结束，后续状态与最终结果待汇总。', text)
text = re.sub(r'### 后续安排\n.*',
              '### 后续安排\n\n先汇总TORE后续训练与固定条件复评结果。'
              '新增三项按各自GPU冒烟结果确定可行批量，再执行冻结的快测方案。'
              '本轮不新增基础对照或token平均对照，不提前融合TORE。\n', text, flags=re.S)
if '朋友' in text or '待豆包同步' in text:
    raise RuntimeError('正文仍混入协作或交付措辞')
daily.write_text(text, encoding='utf-8')
whole = combined.read_text(encoding='utf-8')
replacement = '## 2026-11-26\n\n' + text.split('\n', 1)[1].strip() + '\n\n'
whole, count = re.subn(r'## 2026-11-26\n.*?(?=## 附录A)', replacement,
                      whole, flags=re.S)
if count != 1:
    raise RuntimeError('日期节定位失败')
whole = re.sub(r'\*\*最新状态（11月25日）\*\*：[^\n]*',
               '**最新状态（11月26日）**：CSA快测结束，日志raw最高61.670%；'
               'TORE最终结果待汇总。全量提前Stage-2为80.367%（1400/1742条记录）。'
               '全局token、SECNet＋IMP机制SNN双分支、基础网络换Muon三项准备完成，尚未启动训练。', whole)
whole = whole.replace('接收方实际卡数及配置待回收核验', '实际卡数及配置当时待核验')
whole = whole.replace('以下为接收方本次反馈，反馈未附具体查询时间，本地尚未登录目标机独立核验',
                      '以下为当时保存的进度，未附具体查询时间，尚未独立核验')
whole = whole.replace('接收方反馈三个训练进程正常', '当时记录三个训练进程正常')
whole = whole.replace('属于接收方反馈', '尚属待核验状态')
combined.write_text(whole, encoding='utf-8')
print('Updated daily and combined; daily characters:', len(text))
