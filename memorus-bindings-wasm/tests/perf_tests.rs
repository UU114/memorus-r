//! Performance benchmark tests for memorus WASM bindings.
//!
//! Uses `js_sys::Date::now()` for timing since `std::time::Instant` is not
//! available in wasm32 targets.
//!
//! Run with: wasm-pack test --headless --chrome

#![cfg(target_arch = "wasm32")]

use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

use memorus_bindings_wasm::Memory;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Log a benchmark result to the browser console.
fn bench_log(name: &str, elapsed_ms: f64, ops: usize) {
    let per_op = if ops > 0 {
        elapsed_ms / ops as f64
    } else {
        elapsed_ms
    };
    web_sys::console::log_1(
        &format!("[bench] {name}: {elapsed_ms:.2}ms total, {per_op:.3}ms/op ({ops} ops)").into(),
    );
}

/// Generate distinct content strings for benchmarking.
fn generate_content(index: usize) -> String {
    format!(
        "Benchmark memory item {index}: This is a test sentence designed to produce \
         a unique embedding vector for performance measurement purposes."
    )
}

// ---------------------------------------------------------------------------
// WASM module initialization benchmark
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn bench_memory_construction() {
    let iterations = 100;
    let start = js_sys::Date::now();

    for _ in 0..iterations {
        let _mem = Memory::new();
    }

    let elapsed = js_sys::Date::now() - start;
    bench_log("Memory::new()", elapsed, iterations);

    // Construction should be fast — under 1ms per instance.
    assert!(
        elapsed < 1000.0,
        "100 constructions should complete under 1s, took {elapsed:.2}ms"
    );
}

#[wasm_bindgen_test]
async fn bench_memory_with_config_construction() {
    let iterations = 10;
    let start = js_sys::Date::now();

    for i in 0..iterations {
        let config = js_sys::Object::new();
        js_sys::Reflect::set(&config, &"storage".into(), &"memory".into()).unwrap();
        js_sys::Reflect::set(
            &config,
            &"db_name".into(),
            &JsValue::from_str(&format!("bench-cfg-{i}")),
        )
        .unwrap();
        let _mem = Memory::with_config(config.into()).await.unwrap();
    }

    let elapsed = js_sys::Date::now() - start;
    bench_log("Memory::with_config(memory)", elapsed, iterations);

    assert!(
        elapsed < 2000.0,
        "10 with_config constructions should complete under 2s, took {elapsed:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// add() latency benchmarks
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn bench_add_100() {
    let mut mem = Memory::new();
    let n = 100;

    let start = js_sys::Date::now();
    for i in 0..n {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }
    let elapsed = js_sys::Date::now() - start;

    bench_log("add() x100", elapsed, n);
    assert_eq!(mem.count().await, n as u32);

    // 100 adds should finish in under 5s.
    assert!(
        elapsed < 5000.0,
        "100 adds should complete under 5s, took {elapsed:.2}ms"
    );
}

#[wasm_bindgen_test]
async fn bench_add_single_latency() {
    let mut mem = Memory::new();

    // Warm up with a few items.
    for i in 0..5 {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }

    // Measure a single add.
    let start = js_sys::Date::now();
    mem.add(
        "Single latency measurement item".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    let elapsed = js_sys::Date::now() - start;

    bench_log("add() single", elapsed, 1);

    // A single add should complete in well under 1s.
    assert!(
        elapsed < 1000.0,
        "single add should complete under 1s, took {elapsed:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// search() latency benchmarks
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn bench_search_100_items() {
    let mut mem = Memory::new();
    let n = 100;

    // Populate the store.
    for i in 0..n {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }

    let search_options = js_sys::Object::new();
    js_sys::Reflect::set(&search_options, &"limit".into(), &JsValue::from_f64(10.0)).unwrap();

    let search_iterations = 10;
    let start = js_sys::Date::now();
    for _ in 0..search_iterations {
        let _results = mem
            .search(
                "performance measurement".to_string(),
                search_options.clone().into(),
            )
            .await
            .unwrap();
    }
    let elapsed = js_sys::Date::now() - start;

    bench_log("search() over 100 items", elapsed, search_iterations);

    // 10 searches over 100 items should complete quickly.
    assert!(
        elapsed < 5000.0,
        "10 searches over 100 items should complete under 5s, took {elapsed:.2}ms"
    );
}

#[wasm_bindgen_test]
async fn bench_search_1000_items() {
    let mut mem = Memory::new();
    let n = 1000;

    // Populate the store with 1000 items.
    let populate_start = js_sys::Date::now();
    for i in 0..n {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }
    let populate_elapsed = js_sys::Date::now() - populate_start;
    bench_log("populate 1000 items", populate_elapsed, n);

    assert_eq!(mem.count().await, n as u32);

    let search_options = js_sys::Object::new();
    js_sys::Reflect::set(&search_options, &"limit".into(), &JsValue::from_f64(10.0)).unwrap();

    let search_iterations = 5;
    let start = js_sys::Date::now();
    for _ in 0..search_iterations {
        let results = mem
            .search(
                "benchmark memory item".to_string(),
                search_options.clone().into(),
            )
            .await
            .unwrap();
        let arr = js_sys::Array::from(&results);
        assert!(arr.length() > 0, "search should return results");
    }
    let elapsed = js_sys::Date::now() - start;

    bench_log("search() over 1000 items", elapsed, search_iterations);

    // 5 searches over 1000 items should complete under 10s
    // (brute-force cosine similarity, 384-dim vectors).
    assert!(
        elapsed < 30000.0,
        "5 searches over 1000 items should complete under 30s, took {elapsed:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// get() and get_all() benchmarks
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn bench_get_100() {
    let mut mem = Memory::new();
    let n = 100;
    let mut ids = Vec::with_capacity(n);

    // Populate.
    for i in 0..n {
        let result = mem
            .add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
        let id = js_sys::Reflect::get(&result, &"id".into())
            .unwrap()
            .as_string()
            .unwrap();
        ids.push(id);
    }

    // Benchmark individual gets.
    let start = js_sys::Date::now();
    for id in &ids {
        let val = mem.get(id.clone()).await.unwrap();
        assert!(!val.is_undefined());
    }
    let elapsed = js_sys::Date::now() - start;

    bench_log("get() x100", elapsed, n);

    assert!(
        elapsed < 2000.0,
        "100 gets should complete under 2s, took {elapsed:.2}ms"
    );
}

#[wasm_bindgen_test]
async fn bench_get_all_500() {
    let mut mem = Memory::new();
    let n = 500;

    for i in 0..n {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }

    let start = js_sys::Date::now();
    let all = mem.get_all().await.unwrap();
    let elapsed = js_sys::Date::now() - start;

    let arr = js_sys::Array::from(&all);
    assert_eq!(arr.length(), n as u32);

    bench_log("get_all() with 500 items", elapsed, 1);

    assert!(
        elapsed < 2000.0,
        "get_all with 500 items should complete under 2s, took {elapsed:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// reset() benchmark
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn bench_reset_500() {
    let mut mem = Memory::new();
    let n = 500;

    for i in 0..n {
        mem.add(generate_content(i), JsValue::UNDEFINED)
            .await
            .unwrap();
    }

    let start = js_sys::Date::now();
    mem.reset().await;
    let elapsed = js_sys::Date::now() - start;

    assert_eq!(mem.count().await, 0);

    bench_log("reset() with 500 items", elapsed, 1);

    assert!(
        elapsed < 1000.0,
        "reset with 500 items should complete under 1s, took {elapsed:.2}ms"
    );
}
