"""Hybrid Semantic Cache middleware components.

Pipeline order applied to every incoming query:

    normalize_text  ->  rewrite_query  ->  (supervisor route + cacheability)
                    ->  SemanticCache (FAISS + SQLite, LRU eviction)
"""
