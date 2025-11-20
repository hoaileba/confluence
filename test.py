import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict, Tuple
from collections import defaultdict

# ==========================================
# 1. ENCODER (Sinh Vector Dense & Sparse)
# ==========================================
class LightweightHybridEncoder:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.device = "cpu"        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def chunk_text(self, text: str, max_tokens: int = 256, overlap: int = 32) -> List[str]:
        tokens = self.tokenizer.tokenize(text)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        stride = max_tokens - overlap
        for i in range(0, len(tokens), stride):
            chunk_tokens = tokens[i : i + max_tokens]
            chunks.append(self.tokenizer.convert_tokens_to_string(chunk_tokens))
        return chunks

    def encode(self, text: str):
        inputs = self.tokenizer(text, padding=True, truncation=True, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
        
        # Dense (Mean Pooling + Normalize)
        token_embeddings = outputs.last_hidden_state
        mask = inputs['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask, 1)
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        dense_vec = sum_embeddings / sum_mask
        dense_vec = torch.nn.functional.normalize(dense_vec, p=2, dim=1)

        # Sparse (Attention-based BM42)
        cls_attention = torch.mean(outputs.attentions[-1], dim=1)[:, 0, :]
        
        input_ids = inputs['input_ids'][0].cpu().numpy()
        scores = cls_attention[0].cpu().numpy()
        
        # Tạo {token_id: score}
        sparse_vec = {}
        special_ids = set(self.tokenizer.all_special_ids)
        
        for token_id, score in zip(input_ids, scores):
            if token_id in special_ids or score <= 0:
                continue
            # Scale score
            val = score * 100.0
            # Max pooling nếu token lặp lại
            if token_id in sparse_vec:
                sparse_vec[token_id] = max(sparse_vec[token_id], val)
            else:
                sparse_vec[token_id] = val
                
        return dense_vec[0].cpu().numpy(), sparse_vec


class LocalHybridIndex:
    def __init__(self):
        self.documents = []
        self.dense_matrix = None 
        self.inverted_index = defaultdict(dict)

    def add(self, dense_vec, sparse_vec, payload):
        """Thêm 1 document vào index"""
        doc_idx = len(self.documents)
        self.documents.append(payload)
        
        if self.dense_matrix is None:
            self.dense_matrix = np.array([dense_vec])
        else:
            self.dense_matrix = np.vstack([self.dense_matrix, dense_vec])
            
        for token_id, score in sparse_vec.items():
            self.inverted_index[token_id][doc_idx] = score

    def search_dense(self, query_vec, top_k=5):
        """Tìm kiếm bằng phép nhân ma trận (Dot Product)"""
        if self.dense_matrix is None: return []
        
        scores = np.dot(query_vec, self.dense_matrix.T)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(idx, scores[idx]) for idx in top_indices]

    def search_sparse(self, query_sparse_vec, top_k=5):
        """Tìm kiếm bằng Inverted Index"""
        doc_scores = defaultdict(float)
        
        for token_id, query_weight in query_sparse_vec.items():
            if token_id in self.inverted_index:
                for doc_idx, doc_weight in self.inverted_index[token_id].items():
                    doc_scores[doc_idx] += query_weight * doc_weight
        
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return sorted_docs

    def search_hybrid(self, dense_vec, sparse_vec, top_k=5, rrf_k=60):
        dense_hits = self.search_dense(dense_vec, top_k=top_k*2)
        sparse_hits = self.search_sparse(sparse_vec, top_k=top_k*2)
        
        rrf_scores = defaultdict(float)
        for rank, (doc_idx, score) in enumerate(dense_hits):
            rrf_scores[doc_idx] += 1 / (rrf_k + rank + 1)
            
        for rank, (doc_idx, score) in enumerate(sparse_hits):
            rrf_scores[doc_idx] += 1 / (rrf_k + rank + 1)

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for doc_idx, score in sorted_rrf:
            results.append({
                "score": score,
                "payload": self.documents[doc_idx]
            })
        return results

# ==========================================
# 3. MAIN APP
# ==========================================
if __name__ == "__main__":
    # --- SETUP ---
    encoder = LightweightHybridEncoder()
    db = LocalHybridIndex()
    
    # --- DATA (Dài + Anh/Việt) ---
    raw_data = [
        {"id": "doc1", "text": "Kiến trúc RAG giúp AI trả lời chính xác hơn dựa trên dữ liệu riêng. Việc chunking văn bản là bước quan trọng."},
        {"id": "doc2", "text": "BM42 algorithms use attention mechanisms to create sparse vectors efficiently. It is better than TF-IDF."},
        {"id": "doc3", "text": "Món phở là đặc sản của Việt Nam, nước dùng được hầm từ xương bò trong nhiều giờ."},
        {"id": "doc4", "text": "To optimize LLM inference, we can use quantization techniques like GPTQ or AWQ on GPUs."}
    ]
    
    print("\n🚀 Đang Indexing dữ liệu...")
    for item in raw_data:
        chunks = encoder.chunk_text(item["text"])
        for chunk in chunks:
            dense, sparse = encoder.encode(chunk)
            db.add(dense, sparse, {"parent_id": item["id"], "text": chunk})
            
    print(f"✅ Đã index {len(db.documents)} chunks.")

    # --- SEARCH TEST ---
    def run_query(query):
        print(f"\n🔎 Query: '{query}'")
        q_dense, q_sparse = encoder.encode(query)
        results = db.search_hybrid(q_dense, q_sparse, top_k=2)
        
        for res in results:
            print(f"  Op Score: {res['score']:.4f} | Text: {res['payload']['text']}")

    # Case 1: Tiếng Việt (Semantic)
    run_query("làm sao để AI trả lời đúng hơn")
    
    # Case 2: Tiếng Anh (Keyword + Tech)
    run_query("thuật toán trí tuệ nhân tạo")
    
    # Case 3: Keyword hiếm (Phở)
    run_query("món ăn từ xương bò")