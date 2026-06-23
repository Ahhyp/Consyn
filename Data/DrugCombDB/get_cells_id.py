import pandas as pd

# 读取 CSV，假设第一列是细胞系 ID，无表头（或有表头，根据实际情况调整）
df = pd.read_csv('Expression.csv', index_col=0)  # 将第一列设为索引
cell_line_ids = df.index.tolist()  # 提取所有细胞系 ID

# 如果 CSV 有表头，可能需要调整：
# df = pd.read_csv('Expressions.csv')
# cell_line_ids = df.iloc[:, 0].tolist()

print(f"共提取到 {len(cell_line_ids)} 个细胞系 ID:")
print(cell_line_ids)

# 保存为文本文件，便于后续使用
with open('cell_line_ids.txt', 'w') as f:
    for cid in cell_line_ids:
        f.write(f"{cid}\n")
        
        
