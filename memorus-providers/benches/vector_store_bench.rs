//! Criterion benchmarks for VectorStore backends.
//!
//! Run with: cargo bench -p memorus-providers --bench vector_store_bench --features sqlite

use criterion::{criterion_group, criterion_main, Criterion};
use memorus_core::traits::vector_store::{mock::MockVectorStore, Payload, VectorStore};
use serde_json::json;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn gen_vector(dim: usize, seed: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| ((i + seed) as f32 * 0.1).sin())
        .collect()
}

fn gen_payload(index: usize) -> Payload {
    let mut p = Payload::new();
    p.insert("index".to_string(), json!(index));
    p.insert(
        "category".to_string(),
        json!(["A", "B", "C"][index % 3]),
    );
    p.insert("text".to_string(), json!(format!("document {index}")));
    p
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

fn bench_insert(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut group = c.benchmark_group("vectorstore_insert");

    // --- MockVectorStore ---
    group.bench_function("mock_insert_100", |b| {
        b.to_async(&rt).iter(|| async {
            let store = MockVectorStore::new();
            store.create_col("bench", 384).await.unwrap();
            let vecs: Vec<Vec<f32>> = (0..100).map(|i| gen_vector(384, i)).collect();
            let payloads: Vec<Payload> = (0..100).map(gen_payload).collect();
            store.insert("bench", &vecs, &payloads).await.unwrap();
        });
    });

    // --- SQLite ---
    #[cfg(feature = "sqlite")]
    {
        use memorus_core::config::VectorStoreConfig;
        use memorus_providers::vector::SqliteVectorStore;
        use std::collections::HashMap;

        group.bench_function("sqlite_insert_100", |b| {
            b.to_async(&rt).iter(|| async {
                let config = VectorStoreConfig {
                    provider: "sqlite".to_string(),
                    collection_name: "bench".to_string(),
                    url: None,
                    api_key: None,
                    path: None,
                    embedding_dims: None,
                    extra: HashMap::new(),
                };
                let store = SqliteVectorStore::new(&config).unwrap();
                store.create_col("bench", 384).await.unwrap();
                let vecs: Vec<Vec<f32>> = (0..100).map(|i| gen_vector(384, i)).collect();
                let payloads: Vec<Payload> = (0..100).map(gen_payload).collect();
                store.insert("bench", &vecs, &payloads).await.unwrap();
            });
        });
    }

    // --- FAISS ---
    #[cfg(feature = "faiss")]
    {
        use memorus_core::config::VectorStoreConfig;
        use memorus_providers::vector::FaissVectorStore;
        use std::collections::HashMap;

        group.bench_function("faiss_insert_100", |b| {
            b.to_async(&rt).iter(|| async {
                let config = VectorStoreConfig {
                    provider: "faiss".to_string(),
                    collection_name: "bench".to_string(),
                    url: None,
                    api_key: None,
                    path: None,
                    embedding_dims: None,
                    extra: HashMap::new(),
                };
                let store = FaissVectorStore::new(&config).unwrap();
                store.create_col("bench", 384).await.unwrap();
                let vecs: Vec<Vec<f32>> = (0..100).map(|i| gen_vector(384, i)).collect();
                let payloads: Vec<Payload> = (0..100).map(gen_payload).collect();
                store.insert("bench", &vecs, &payloads).await.unwrap();
            });
        });
    }

    group.finish();
}

fn bench_search(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut group = c.benchmark_group("vectorstore_search");

    // --- MockVectorStore ---
    group.bench_function("mock_search_top10", |b| {
        let store = rt.block_on(async {
            let s = MockVectorStore::new();
            s.create_col("bench", 384).await.unwrap();
            let vecs: Vec<Vec<f32>> = (0..500).map(|i| gen_vector(384, i)).collect();
            let payloads: Vec<Payload> = (0..500).map(gen_payload).collect();
            s.insert("bench", &vecs, &payloads).await.unwrap();
            s
        });

        let query = gen_vector(384, 999);
        b.to_async(&rt).iter(|| {
            let q = query.clone();
            let s = &store;
            async move {
                s.search("bench", &q, 10, None).await.unwrap();
            }
        });
    });

    // --- SQLite ---
    #[cfg(feature = "sqlite")]
    {
        use memorus_core::config::VectorStoreConfig;
        use memorus_providers::vector::SqliteVectorStore;
        use std::collections::HashMap;

        group.bench_function("sqlite_search_top10", |b| {
            let store = rt.block_on(async {
                let config = VectorStoreConfig {
                    provider: "sqlite".to_string(),
                    collection_name: "bench".to_string(),
                    url: None,
                    api_key: None,
                    path: None,
                    embedding_dims: None,
                    extra: HashMap::new(),
                };
                let s = SqliteVectorStore::new(&config).unwrap();
                s.create_col("bench", 384).await.unwrap();
                let vecs: Vec<Vec<f32>> = (0..500).map(|i| gen_vector(384, i)).collect();
                let payloads: Vec<Payload> = (0..500).map(gen_payload).collect();
                s.insert("bench", &vecs, &payloads).await.unwrap();
                s
            });

            let query = gen_vector(384, 999);
            b.to_async(&rt).iter(|| {
                let q = query.clone();
                let s = &store;
                async move {
                    s.search("bench", &q, 10, None).await.unwrap();
                }
            });
        });
    }

    // --- FAISS ---
    #[cfg(feature = "faiss")]
    {
        use memorus_core::config::VectorStoreConfig;
        use memorus_providers::vector::FaissVectorStore;
        use std::collections::HashMap;

        group.bench_function("faiss_search_top10", |b| {
            let store = rt.block_on(async {
                let config = VectorStoreConfig {
                    provider: "faiss".to_string(),
                    collection_name: "bench".to_string(),
                    url: None,
                    api_key: None,
                    path: None,
                    embedding_dims: None,
                    extra: HashMap::new(),
                };
                let s = FaissVectorStore::new(&config).unwrap();
                s.create_col("bench", 384).await.unwrap();
                let vecs: Vec<Vec<f32>> = (0..500).map(|i| gen_vector(384, i)).collect();
                let payloads: Vec<Payload> = (0..500).map(gen_payload).collect();
                s.insert("bench", &vecs, &payloads).await.unwrap();
                s
            });

            let query = gen_vector(384, 999);
            b.to_async(&rt).iter(|| {
                let q = query.clone();
                let s = &store;
                async move {
                    s.search("bench", &q, 10, None).await.unwrap();
                }
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_insert, bench_search);
criterion_main!(benches);
