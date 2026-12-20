from app import assistant as A

ix = A.get_index(rebuild=True)
print("embedding dimension:", ix.dim, "| collection count:", ix.col.count())
print("metadata-filtered query (category RF):", ix.dense("refund for cancelled order", 5, where={"category": "RF"}))