import faiss
import numpy as np
import pickle
import os

class Similarity:
    def __init__(self, dimension=512, index_file="face_db.index", meta_file="metadata.pkl"):
        self.dimension = dimension
        self.index_file = index_file
        self.meta_file = meta_file
        
        # اگر فایل وجود داشت، لود کن؛ در غیر این صورت ایندکس جدید بساز
        if os.path.exists(index_file) and os.path.exists(meta_file):
            self.index = faiss.read_index(index_file)
            with open(meta_file, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Database loaded: {self.index.ntotal} faces found.")
        else:
            self.index = faiss.IndexFlatIP(dimension)
            self.metadata = []
            print("New database created.")

    def add_embeddings(self, embeddings: np.ndarray, labels: list):
        embeddings = embeddings.astype("float32")
        # نرمال سازی برای شباهت کسینوسی
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.clip(norms, 1e-12, None)
        
        self.index.add(embeddings)
        self.metadata.extend(labels)
        self.save_db()

    def save_db(self):
        faiss.write_index(self.index, self.index_file)
        with open(self.meta_file, 'wb') as f:
            pickle.dump(self.metadata, f)

    def search(self,query: np.ndarray, top_k=1, threshold=0.6):
        if self.index.ntotal== 0:
            return "Unknown",0.0
            
        query = query.astype("float32")
        if query.ndim == 1:
            query = query.reshape(1, -1)
            
        # نرمال سازی کوئری
        norm = np.linalg.norm(query, axis=1, keepdims=True)
        query = query / np.clip(norm, 1e-12, None)

        distances, indices = self.index.search(query, top_k)
        
        # بررسی آستانه شباهت (Threshold)
        best_score = distances[0][0]
        if best_score > threshold:
            return self.metadata[indices[0][0]], best_score
        
        else:
            
            return "Unknown", best_score
            