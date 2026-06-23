# Data Directory

## Datasets

### DrugCombDB（主数据集）

DrugCombDB 是最大规模的药物联用数据库之一，本实验使用预处理后的版本。

| 统计 | 值 |
|------|-----|
| 样本数 | 63,010 |
| 药物数 | 611 |
| 细胞系数 | 68 |
| 正样本 (synergy ≥ 0) | 28,254 |
| 负样本 (synergy < 0) | 34,756 |

**文件说明：**

| 文件 | 格式 | 说明 |
|------|------|------|
| `DrugCombDB/drug_combinations.csv` | CSV | 药物组合 + 细胞系 + 协同分数。列：`Drug1,Drug2,cell,drug1_db,drug2_db,synergy` |
| `DrugCombDB/drugsmiles.csv` | CSV | 药物 SMILES 序列。列：`DBname,Smiles`（764 条，含异构体） |
| `DrugCombDB/drug_features.csv` | CSV | 769 维 Morgan 分子指纹（ECFP 特征），按 `0~768` 列索引 |
| `DrugCombDB/Expression.csv` | CSV | 68 个细胞系 × 16,383 个基因的表达矩阵（标准化后） |
| `DrugCombDB/drug_protein.csv` | CSV | 药物-靶点关联（5,290 条）。列：`drug,protein` |
| `DrugCombDB/cell_protein.csv` | CSV | 细胞系-蛋白质关联（23,503 条）。列：`GeneSym,source_desc,protein,cell,Tissue,target_id,weight` |
| `DrugCombDB/protein-protein_network.xlsx` | XLSX | 人类蛋白质-蛋白质交互网络（13,945 条） |
| `DrugCombDB/cell_line_ids.txt` | TXT | 细胞系 ID 列表 |
| `DrugCombDB/get_cells_id.py` | PY | 提取细胞系 ID 的辅助脚本 |

**图构建流程** (`Utils/graph_constrct.py`):
1. 药物 + 细胞系 + 蛋白质 → 3 类节点
2. drug-protein + cell-protein + PPI → 6 类边（含反向边）
3. 药物节点特征：769 维分子指纹；细胞系节点：16,383 维基因表达；蛋白质节点：300 维随机初始化

---

### OncologyScreen（辅助数据集）

无偏倚肿瘤化合物筛选数据集，用于验证模型泛化能力。

| 统计 | 值 |
|------|-----|
| 样本数 | 4,176 |
| 药物数 | 21 |
| 细胞系数 | 29 |
| 正样本 (synergy ≥ 0) | 2,257 |
| 负样本 (synergy < 0) | 1,919 |

文件结构与 DrugCombDB 一致：`drug_combinations.csv`, `drugsmiles.csv`, `drug_features.csv`, `Expression.csv`, `drug_protein.csv`, `cell_protein.csv`, `protein-protein_network.xlsx`。

---

### 其他数据

| 文件 | 说明 |
|------|------|
| `CCLE_expression.csv` | Cancer Cell Line Encyclopedia 全量基因表达矩阵（~1,271 细胞系 × 19,120 基因）。用作表达数据参考和标准化基准 |
| `sample_info.csv` | DepMap 细胞系元数据（1,777 条）：系别、亚型、组织来源、培养条件等 |
| `h.all.v2026.1.Hs.symbols.gmt` | MSigDB Hallmark 50 条通路基因集（Gene Symbols） |
| `h.all.v2026.1.Hs.entrez.gmt` | 同上，Entrez ID 版本 |
| `entrez_symbol_map.json` | Entrez ID ↔ Gene Symbol 映射表 |

---

## 标签处理

协同分数 (synergy) 按阈值二值化：
- **正类 (1)**：synergy ≥ 0（协同 / 加性）
- **负类 (0)**：synergy < 0（拮抗）

## 数据来源

- DrugCombDB: http://drugcombdb.denglab.org/main
- OncologyScreen: http://www.bioinf.jku.at/software/DeepSynergy/
- CCLE: https://sites.broadinstitute.org/ccle
- MSigDB Hallmark: https://www.gsea-msigdb.org/gsea/msigdb
