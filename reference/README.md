# 结果来源说明

`optimized_runs/q008` 与 `optimized_runs/q004` 是已核对的优化版本NightReID结果，分别为全局质量门槛0.08与0.04，Part权重0.5、BF dropout0.5。最优mAP均在110轮，指标同轮配对。

本目录根部原有JSON、CSV和VALIDATION.md属于早期整理版的历史记录，不覆盖后来加入的输入归一化、邻居质量筛选和PartFormer。

仓库当前默认NightReID YAML为服务器最新调参快照：q0.06、Part0.25、dropout0.3。不得将其他配置的结果当作该默认配置的验证结果。
