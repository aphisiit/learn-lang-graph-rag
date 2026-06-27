"""
Pydantic v2 compatibility shim for llama-index-vector-stores-qdrant==0.1.4.

Two bugs surface with llama-index-core>=0.14 (Pydantic v2):

1. Optional[str] model fields had no explicit default=None — Pydantic v2 treats
   them as required, whereas Pydantic v1 auto-defaulted them to None.

2. The original __init__ sets private attrs (_client, _collection_initialized, …)
   BEFORE calling super().__init__(). Pydantic v2 resets __pydantic_private__ inside
   super().__init__(), wiping those values out.

This subclass fixes both: provides explicit field defaults and overrides __init__
to call Pydantic's init first, then set private attrs afterward.
"""
from typing import Any, Optional

import qdrant_client as _qc
from llama_index.vector_stores.qdrant import QdrantVectorStore as _QdrantVectorStore


class QdrantVectorStore(_QdrantVectorStore):
    # Explicit Pydantic v2 defaults for fields that were Optional in v1
    path: Optional[str] = None
    url: Optional[str] = None
    api_key: Optional[str] = None
    batch_size: int = 64
    parallel: int = 1
    max_retries: int = 3
    enable_hybrid: bool = False

    def __init__(
        self,
        collection_name: str,
        client: Optional[Any] = None,
        aclient: Optional[Any] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        batch_size: int = 64,
        parallel: int = 1,
        max_retries: int = 3,
        client_kwargs: Optional[dict] = None,
        enable_hybrid: bool = False,
        sparse_doc_fn: Optional[Any] = None,
        sparse_query_fn: Optional[Any] = None,
        hybrid_fusion_fn: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        # Step 1 — initialize Pydantic model fields and __pydantic_private__
        # We skip _QdrantVectorStore.__init__ (which sets private attrs before super())
        # and call BasePydanticVectorStore.__init__ directly.
        super(_QdrantVectorStore, self).__init__(
            collection_name=collection_name,
            url=url,
            api_key=api_key,
            batch_size=batch_size,
            parallel=parallel,
            max_retries=max_retries,
            client_kwargs=client_kwargs or {},
            enable_hybrid=enable_hybrid,
            **kwargs,
        )

        # Step 2 — set private attrs AFTER Pydantic has initialised __pydantic_private__
        _kw = client_kwargs or {}
        if client is None and aclient is None:
            if url is None:
                raise ValueError("Must provide either a QdrantClient instance or a url.")
            self._client = _qc.QdrantClient(url=url, api_key=api_key, **_kw)
            self._aclient = _qc.AsyncQdrantClient(url=url, api_key=api_key, **_kw)
        else:
            self._client = client
            self._aclient = aclient

        self._collection_initialized = (
            self._collection_exists(collection_name) if self._client is not None else False
        )

        self._sparse_doc_fn = sparse_doc_fn
        self._sparse_query_fn = sparse_query_fn
        self._hybrid_fusion_fn = hybrid_fusion_fn

        if enable_hybrid:
            from llama_index.vector_stores.qdrant.utils import (
                default_sparse_encoder,
                relative_score_fusion,
            )
            self._sparse_doc_fn = sparse_doc_fn or default_sparse_encoder(
                "naver/efficient-splade-VI-BT-large-doc"
            )
            self._sparse_query_fn = sparse_query_fn or default_sparse_encoder(
                "naver/efficient-splade-VI-BT-large-query"
            )
            self._hybrid_fusion_fn = hybrid_fusion_fn or relative_score_fusion
