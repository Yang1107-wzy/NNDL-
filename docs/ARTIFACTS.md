# Artifact selection / 成果版本记录

- Presentation / 展示：根目录 `NNDL（final）(12.19).pptx` 为 29 页，选作 `slides/group-final-12-19.pptx`；根目录 `NNDL（final）.pptx` 为 27 页，保留较早版本。
- Report / 报告：根目录 `Report_NNDL_Group1.pdf` 收录为 `reports/group-report.pdf`；DOCX 原件保留。报告记载组长和各人的讲解部分。
- Source / 源码：选用 `BFE.py`、`conv1d.py`、`transform.py` 放入 `src/`。仅将写死的个人数据目录替换为可选 `GLUCOSE_DATA_DIR`；模型算法不改。
- Results / 结果：四个预测 CSV 收录于 `results/`。这些文件无评测真值，不能据此计算独立 RMSE。仓库缺少脚本需要的 `train.csv`。
