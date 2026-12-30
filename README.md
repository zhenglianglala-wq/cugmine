# CUGmine 六类矿区地物分割

[实验指标 CSV](results/metrics.csv) · [边界消融](archive/cugmine_vssd_20261211/boundary_ablation_test.json) · [E1–E7 模型](archive/cugmine_e1_e7_20261229/network.py) · [训练入口](archive/cugmine_e1_e7_20261229/experiment.py)

截至 2026-12-29 的实验快照。地理隔离测试中，独立完成训练的 14 组里，**boundary_followup 的 mIoU 最高，为 67.35%**。它使用冻结的边界模型，新增 30,723 个可训练参数。相对原边界模型，道路 IoU 提升 2.56 个百分点，水体下降 1.50 个百分点。

## 地理隔离实验

[划分记录](archive/cugmine_e1_e7_20261229/geo.json)按区域分开训练、验证、测试，分别为 1,289 / 142 / 175 张，覆盖 48 / 7 / 15 个区域。根据验证集选择权重。表中验证和测试均为六类 mIoU，OA 和分项为测试指标，单位为 %。先汇总全体像素的混淆矩阵，再对六类 IoU 等权平均。点击实验名查看混淆矩阵，同目录有训练配置和逐轮验证记录。

<!-- scores -->
|实验 · 点击查原始结果|参数 M|最佳/结束轮|验证|测试|OA|草地|林地|建筑|道路|裸地|水体|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[boundary_followup](archive/cugmine_boundary_followup_20261210/runs/boundary_followup/final.json)|87.32|14/16|75.66|67.35|86.07|65.49|89.52|74.14|60.49|58.33|56.14|
|[boundary_bands](archive/cugmine_two_ideas_20261207/runs/boundary_bands/final.json)|87.29|30/40|75.24|67.06|85.93|65.35|89.51|73.91|57.93|58.03|57.64|
|[baseline](archive/cugmine_suite_20261210/runs/baseline/final.json)|86.91|29/39|73.80|65.98|86.09|65.65|88.86|71.93|58.30|62.34|48.84|
|[geo_region_contour_seed42](archive/cugmine_region_contour_20261207/runs/geo_region_contour_seed42/final.json)|87.27|12/22|70.67|63.58|84.85|64.13|88.18|70.20|55.35|56.69|46.97|
|[color_consensus](archive/cugmine_suite_20261210/runs/color_consensus/final.json)|86.96|14/24|72.14|63.19|84.99|64.28|89.19|69.80|51.32|54.15|50.40|
|[topology_dino](archive/cugmine_suite_20261210/runs/topology_dino/final.json)|86.94|12/22|70.60|62.62|85.39|65.86|88.63|71.36|51.74|59.86|38.28|
|[class_queries](archive/cugmine_suite_20261210/runs/class_queries/final.json)|49.79|9/19|66.87|62.59|83.78|62.39|86.83|71.94|52.22|55.78|46.37|
|[vssd_base](archive/cugmine_vssd_20261211/runs/vssd_base/final.json)|28.14|23/33|65.12|62.34|84.62|61.09|87.96|67.81|52.19|60.04|44.94|
|[vssd_region](archive/cugmine_vssd_20261211/runs/vssd_region/final.json)|28.16|15/25|65.97|61.78|84.34|62.02|87.40|67.20|51.00|60.56|42.50|
|[color_isolation](archive/cugmine_two_ideas_20261207/runs/color_isolation/final.json)|87.28|11/21|67.40|61.68|84.86|63.02|87.89|66.14|50.43|60.49|42.10|
|[vssd_region_color](archive/cugmine_vssd_region_color_20261211/runs/vssd_region_color/final.json)|28.18|15/25|64.30|61.52|84.12|62.46|87.51|68.87|52.16|57.86|40.28|
|[topology_convnext](archive/cugmine_suite_20261210/runs/topology_convnext/final.json)|49.77|3/13|66.08|60.13|83.48|60.49|86.53|67.47|47.09|57.71|41.48|
|[vssd_region_geometry](archive/cugmine_vssd_20261211/runs/vssd_region_geometry/final.json)|28.23|3/13|64.79|58.14|81.78|56.56|84.49|65.06|44.07|58.48|40.16|
|[vssd_region_geometry_color](archive/cugmine_vssd_color_20261211/runs/vssd_region_geometry_color/final.json)|28.25|3/13|64.46|57.99|81.74|54.42|85.11|65.10|45.21|58.40|39.69|
<!-- end scores -->

## 方法索引

|源码|实验与主要改动|
|---|---|
|[区域与轮廓](archive/cugmine_region_contour_20261207/src)|geo_region_contour_seed42 结合 DINOv2、区域类别比例、轮廓监督及类别分数重分配。|
|[调色剥离和边界带](archive/cugmine_two_ideas_20261207/src)|color_isolation 使用调色与类别区域剥离。boundary_bands 用 16、8、4 像素宽度的边界带逐级修正。|
|[对照实验](archive/cugmine_suite_20261210/src)|baseline 使用 DINOv2 和局部卷积。color_consensus 引入四视图一致性。class_queries 使用 ConvNeXt-S 和每类三个查询。topology_convnext 与 topology_dino 加入道路骨架与水体距离监督。|
|[边界改进](archive/cugmine_boundary_followup_20261210/src/boundary_followup.py)|boundary_followup 在冻结的 boundary_bands 上用水平、垂直、空洞卷积和全分辨率细节修正道路与水体。|
|[VSSD 系列](archive/cugmine_vssd_20261211/src/vssd_model.py)|base 使用 96 通道逐级解码和 RGB 细节。region 引入双尺度邻域关联。geometry 增加道路几何和水体内部、距离预测。|
|[区域调色](archive/cugmine_vssd_region_color_20261211/src) · [几何调色](archive/cugmine_vssd_color_20261211/src)|使用线性 RGB 对数色度和局部对比度校正草地、林地和裸地分数，分别测试有无几何模块。|

**未完成** · [overlap_zoom](archive/cugmine_suite_20261210/runs/overlap_zoom/epochs.jsonl) 使用重叠局部窗口解码，仅保存了 12 轮验证记录，未计入测试排名。

### 关键消融与误差

- 同一边界权重在 175 张测试图上的推理消融中，关闭修正为 66.75%，只开道路为 67.57%，道路和水体同时开启为 67.35%。这是测试集诊断，不能作为独立训练或重新选模的证据。
- boundary_followup 中 26.45% 的真实裸地被预测为草地，水体精确率 89.70%，召回率 60.01%。CSV 中两项错分率均以真实类别像素数为分母。
- VSSD 区域版加入调色后，裸地错分草地的比例由 16.55% 升至 21.17%，测试 mIoU 从 61.78% 降至 61.52%。两组带几何的模型最佳轮均为第 3 轮。
- 历史江西零样本结果仅见部分旧实验。区域轮廓、调色剥离、边界带分别为 57.77%、56.56%、60.66%，未混入 CUGmine 排名。

## 原始划分参考

|模型|测试 mIoU|草地|林地|建筑|道路|裸地|水体|
|---|---:|---:|---:|---:|---:|---:|---:|
|VSSD-T + UPerNet（原始划分）|72.94|72.85|90.71|74.43|59.74|71.63|68.27|

另一次去重划分实验（2026-11-02，results_batch2.md）使用 2005 / 321 / 324 张、256 裁剪和滑窗推理，VSSD-T 测试 mIoU 为 **70.57%**，按上表顺序六类 IoU 为 70.94、90.61、72.38、59.96、69.29、60.20。

表中 72.94% 来自 2026-11-04 的 results_batch1proto.md 历史报告。训练、验证、测试分别为 2010 / 322 / 324 张，随机多尺度裁剪，20,000 次迭代。划分、训练和解码配置均与上表不同，不能据此估计单一模块的增益。

## E1–E7 新实验

归档时仍在排队。七组均已完成 CPU 小样本前向、反向和验证检查，尚无正式精度。参数为单个推理模型的参数量。

|实验|参数 M|改动|
|---|---:|---|
|E1|59.74|VSSD-T，512 通道 UPerHead，训练期 FCN 辅助头|
|E2|59.74|E1 加跨区域增强、加权采样和 EMA 教师一致性|
|E3|88.63|DINOv2-B 第 3、6、9、12 层特征，多尺度池化和高分辨率细节重建|
|E4|88.70|E3 加每类 4 个原型，融合 RGB、Lab、色度与纹理|
|E5|88.66|E3 加方向门控卷积和道路残差修正|
|E6|88.63|E3 加与 E2 相同的泛化训练|
|E7|88.73|E3 同时加入原型、道路和泛化训练|

只使用 CUGmine 进行任务训练、验证和测试。输入 512×512，批量 2，累积 4 次，种子 42，最多 80 轮，验证 mIoU 连续 10 轮未提升即停止。按最佳验证权重测试。E1 的数据划分、批量累积和学习率调度与原始划分历史实验不同。

## 复核与续录

1. 在仓库根目录运行 `python3 tools/report.py`。脚本用标准库逐项核对验证集和测试集的混淆矩阵、六类 IoU、mIoU 和 OA，再生成 CSV 和上表。
2. 每组实验位于 `archive/<批次>/runs/<实验名>/`。新增实验时放入去除机器路径的 `run.json`、`epochs.jsonl` 和 `final.json`，重新生成表格并更新状态。仓库是静态快照。
3. [训练代码](archive/cugmine_e1_e7_20261229)保留原项目目录布局。运行前在 network.py 和 env.sh 中设置本地项目根目录，按 splits.json 的相对路径准备 CUGmine 数据，按 network.py 配置预训练权重。安装 PyTorch、torchvision、Pillow、NumPy、SciPy、scikit-image，E1/E2 另需 VSSD 源码及兼容的 MMSegmentation、MMCV、MMEngine，E3–E7 需 DINOv2 源码。在该目录加载 env.sh 后可运行 `"$(python_for E1)" experiment.py E1 --smoke` 检查环境。正式训练去掉 `--smoke`。队列脚本依赖原主机环境。
4. 仓库不包含原始影像、标签、预训练权重、训练检查点或第三方源码。旧脚本保留各批次的模块依赖，部分需要把其他批次的 src 加入 PYTHONPATH。
