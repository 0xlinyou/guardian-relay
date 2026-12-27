# 端云一致性校验（100 条样本，2026-12-24 实测）

## 模型口径
与 W2 基线一致：LightGBM（500 棵、lr 0.05、num_leaves 31、min_child 40、subsample/colsample 0.9，14 类别列 + 10 数值列，目标 AdoptionSpeed≥3）全量训练导出 500 棵树 JSON（1.78MB，在浏览器总模型 ≤5–10MB 预算内）；Platt 校准参数由 StratifiedGroupKFold(RescuerID) 5 折 OOF 拟合（a=0.6446、b=0.0043）。本脚本 OOF AUC 0.6802、Brier 原始 0.2291 → 校准 0.2255（与基线报告 0.6823/0.2285/0.2266 同量级，差异来自子采样随机流与校准拟合方式：此处 OOF 全量拟合 Platt，基线为嵌套留出）。

## 文件
- `train_export.py`：训练 + 导出 `model.json` + 抽 100 条样本（正负各 50，seed 42）写 Python 参考预测 `samples100.json`
- `model.json`：500 棵树（含类别 `==` 分裂的取值集合）+ Platt 参数 + 特征顺序
- `infer.js`：纯 JS 浏览器端推理（无依赖，遍历树求和 → sigmoid → Platt）
- `check.js`：Node 跑 100 条对照，误差 ≥1e-5 退出码 1
- `samples100.json`：样本特征、标签、Python 原始/校准预测

## 实测结果（node check.js）
- 样本 100 条，原始概率最大误差 1.11e-16，校准概率最大误差 1.11e-16，平均误差 7.22e-18
- 验收线 <1e-5：**通过**（浮点机器精度级一致）
- JS 推理 100 条共 88.52ms，单条 0.885ms（远低于 ≤2 秒预算；Node 实测，浏览器同量级）

## 复跑
```
pip install scikit-learn lightgbm pandas numpy
python train_export.py   # 需数据在 ../../hidden_files/data/train/train.csv
node check.js
```
注意：特征向量顺序以 model.json 的 features 为准，前端表单映射须按此顺序组装；类别列传官方字典编码整数。
