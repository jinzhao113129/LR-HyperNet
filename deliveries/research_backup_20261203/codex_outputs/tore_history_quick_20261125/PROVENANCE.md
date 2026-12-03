# 原始事件来源清单

`prepare_cache.py`只接受`schema="tore_exact_provenance_v1"`的JSON。没有真实清单时停止，不根据mark或目录顺序生成替代关系。

顶层字段：

| 字段 | 内容 |
|---|---|
| source_sha256 | train、test源H5的完整SHA256 |
| raw_archive_sha256 | Caltech101.zip完整SHA256 |
| category_to_label | 已核实的原始类别目录名到0–100标签映射 |
| records | 全部3596＋934行对应记录，不能遗漏或重复 |

每条record：

| 字段 | 内容 |
|---|---|
| split、row、label、mark | train/test、H5零基行号、原标签、原mark |
| raw_member、raw_sha256 | ZIP成员全名和该成员解压字节的SHA256 |
| window_start_index、window_stop_index | 移除溢出标记后的原始事件数组半开区间 |
| event_ids_file、event_ids_sha256 | 相对本清单的整数NPY索引文件及摘要；索引相对上述窗口，长度10240，可重复 |
| index_provenance | recorded_at_sampling为采样时保存；uniquely_verified为事后逐点唯一验证，导出器还会遍历窗口原始事件复查，任何一对多均拒绝 |
| time_origin_us、time_scale_us | 原时间归一化的原点和分母，物理单位为微秒 |
| time_quantum_us | 0表示不量化；否则先floor(t/quantum)*quantum，再归一化 |

时间恢复顺序为`(quantized_t - origin) / scale`；x除240、y除180、p从0/1变为−1/1。全部10240点要求绝对误差≤2e−6、rtol=0。此容差仅用于float32归一化误差，不允许用它匹配或猜选原始事件。

原始成员名及内容摘要都用于跨train/test隔离。不同窗口若来自同一原始文件，仍视为同一原始记录，不能跨集合。数值匹配只证明观察一致，不能替代来源索引的可信生成记录。

若旧数据没有保存原始索引，可以尝试在来源/窗口确定后逐点唯一恢复；量化后多个事件可匹配时不允许挑选首项。不能恢复时，需要先找生成缓存或完成可验证的数据重建方案，不能将最近时间、同毫秒首事件或类别排序填入此清单冒充真实索引。本轮没有自动重建/更换划分的授权入口。
