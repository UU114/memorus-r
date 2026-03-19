// Memorus WASM test suite, benchmarks, and interactive demo.
//
// Assumes the WASM package has been built with wasm-pack and the output
// is available at ../pkg/ (default wasm-pack output directory).
//
// Build:  wasm-pack build --target web crates/memorus-bindings-wasm
// Serve:  npx serve crates/memorus-bindings-wasm/www

let Memory = null;
let wasmLoaded = false;
let demoMemory = null;

// ---------------------------------------------------------------------------
// Logging helpers
// ---------------------------------------------------------------------------

function appendLog(elementId, msg, cls = "info") {
    const output = document.getElementById(elementId);
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = msg + "\n";
    output.appendChild(span);
    output.scrollTop = output.scrollHeight;
}

function clearConsole(elementId) {
    const el = document.getElementById(elementId);
    el.textContent = "";
}

function pass(elementId, name) { appendLog(elementId, `  PASS  ${name}`, "pass"); }
function fail(elementId, name, err) { appendLog(elementId, `  FAIL  ${name} - ${err}`, "fail"); }

// ---------------------------------------------------------------------------
// WASM module loading
// ---------------------------------------------------------------------------

async function ensureWasm() {
    if (wasmLoaded) return true;
    try {
        const wasm = await import("../pkg/memorus_bindings_wasm.js");
        await wasm.default();
        Memory = wasm.Memory;
        wasmLoaded = true;
        return true;
    } catch (e) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// CRUD Test Suite
// ---------------------------------------------------------------------------

async function runCrudTests() {
    const btn = document.getElementById("runCrudBtn");
    btn.disabled = true;
    clearConsole("crudOutput");
    appendLog("crudOutput", "Loading WASM module...");

    if (!await ensureWasm()) {
        fail("crudOutput", "module load", "Failed to load WASM module");
        btn.disabled = false;
        return;
    }
    appendLog("crudOutput", "WASM module loaded.\n");

    let passed = 0;
    let failed = 0;

    async function test(name, fn) {
        try {
            await fn();
            pass("crudOutput", name);
            passed++;
        } catch (e) {
            fail("crudOutput", name, e.message || e);
            failed++;
        }
    }

    // --- Core CRUD Tests ---

    appendLog("crudOutput", "--- In-Memory Backend ---", "info");

    await test("new Memory()", async () => {
        const mem = new Memory();
        if (!mem) throw new Error("constructor returned null");
    });

    await test("Memory.withConfig()", async () => {
        const mem = await Memory.withConfig({ storage: "memory", db_name: "test" });
        if (!mem) throw new Error("withConfig returned null");
    });

    await test("add() single + count", async () => {
        const mem = new Memory();
        const c0 = await mem.count();
        if (c0 !== 0) throw new Error(`initial count: ${c0}`);
        const bullet = await mem.add("Hello WASM");
        if (!bullet.id) throw new Error("missing id");
        if (bullet.content !== "Hello WASM") throw new Error("content mismatch");
        const c1 = await mem.count();
        if (c1 !== 1) throw new Error(`count after add: ${c1}`);
    });

    await test("add() batch (5 items)", async () => {
        const mem = new Memory();
        for (let i = 0; i < 5; i++) {
            await mem.add(`batch item ${i}`);
        }
        const count = await mem.count();
        if (count !== 5) throw new Error(`expected 5, got ${count}`);
    });

    await test("get() existing", async () => {
        const mem = new Memory();
        const bullet = await mem.add("get test");
        const got = await mem.get(bullet.id);
        if (!got) throw new Error("got null");
        if (got.content !== "get test") throw new Error("content mismatch");
    });

    await test("get() nonexistent -> undefined", async () => {
        const mem = new Memory();
        const got = await mem.get("nonexistent-id");
        if (got !== undefined) throw new Error(`expected undefined, got ${typeof got}`);
    });

    await test("getAll()", async () => {
        const mem = new Memory();
        await mem.add("first");
        await mem.add("second");
        const all = await mem.getAll();
        if (!Array.isArray(all)) throw new Error("not array");
        if (all.length !== 2) throw new Error(`expected 2, got ${all.length}`);
    });

    await test("update()", async () => {
        const mem = new Memory();
        const bullet = await mem.add("original");
        await mem.update(bullet.id, "updated");
        const got = await mem.get(bullet.id);
        if (got.content !== "updated") throw new Error("update failed");
    });

    await test("update() nonexistent -> error", async () => {
        const mem = new Memory();
        let threw = false;
        try { await mem.update("bad-id", "content"); } catch { threw = true; }
        if (!threw) throw new Error("should have thrown");
    });

    await test("delete()", async () => {
        const mem = new Memory();
        const bullet = await mem.add("to delete");
        await mem.delete(bullet.id);
        const c = await mem.count();
        if (c !== 0) throw new Error(`count after delete: ${c}`);
    });

    await test("delete() -> get returns undefined", async () => {
        const mem = new Memory();
        const bullet = await mem.add("vanish");
        await mem.delete(bullet.id);
        const got = await mem.get(bullet.id);
        if (got !== undefined) throw new Error("should be undefined");
    });

    await test("delete() nonexistent -> error", async () => {
        const mem = new Memory();
        let threw = false;
        try { await mem.delete("bad-id"); } catch { threw = true; }
        if (!threw) throw new Error("should have thrown");
    });

    await test("reset()", async () => {
        const mem = new Memory();
        await mem.add("a");
        await mem.add("b");
        await mem.reset();
        const c = await mem.count();
        if (c !== 0) throw new Error(`count after reset: ${c}`);
    });

    await test("search() with limit", async () => {
        const mem = new Memory();
        await mem.add("Rust systems programming language");
        await mem.add("Python data science");
        await mem.add("JavaScript browser runtime");
        const results = await mem.search("programming", { limit: 2 });
        if (!Array.isArray(results)) throw new Error("not array");
        if (results.length === 0) throw new Error("no results");
        if (results.length > 2) throw new Error("limit not respected");
        if (typeof results[0].score !== "number") throw new Error("missing score");
    });

    await test("search() scores descending", async () => {
        const mem = new Memory();
        await mem.add("Rust programming language");
        await mem.add("Python machine learning");
        await mem.add("JavaScript frontend web");
        await mem.add("Database query optimization");
        const results = await mem.search("Rust programming", { limit: 4 });
        for (let i = 1; i < results.length; i++) {
            if (results[i].score > results[i - 1].score) {
                throw new Error(`scores not descending at index ${i}`);
            }
        }
    });

    await test("add() with metadata", async () => {
        const mem = new Memory();
        const bullet = await mem.add("with meta", { metadata: { tag: "test" } });
        const got = await mem.get(bullet.id);
        if (!got.metadata || got.metadata.tag !== "test") throw new Error("metadata missing");
    });

    // --- IndexedDB Backend Tests ---

    appendLog("crudOutput", "\n--- IndexedDB Backend ---", "info");

    await test("IndexedDB: construct", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-construct" });
        const c = await mem.count();
        if (c !== 0) throw new Error(`expected 0, got ${c}`);
    });

    await test("IndexedDB: add + get", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-add-get" });
        const bullet = await mem.add("idb content");
        const got = await mem.get(bullet.id);
        if (got.content !== "idb content") throw new Error("content mismatch");
    });

    await test("IndexedDB: update", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-update" });
        const bullet = await mem.add("original idb");
        await mem.update(bullet.id, "updated idb");
        const got = await mem.get(bullet.id);
        if (got.content !== "updated idb") throw new Error("update failed");
    });

    await test("IndexedDB: delete + count", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-delete" });
        const bullet = await mem.add("delete me");
        await mem.delete(bullet.id);
        const c = await mem.count();
        if (c !== 0) throw new Error(`count: ${c}`);
    });

    await test("IndexedDB: search", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-search" });
        await mem.add("Rust programming");
        await mem.add("Python science");
        const results = await mem.search("Rust", { limit: 2 });
        if (results.length === 0) throw new Error("no results");
    });

    await test("IndexedDB: persistence across reopens", async () => {
        const dbName = "crud-idb-persist";
        const mem1 = await Memory.withConfig({ storage: "indexeddb", db_name: dbName });
        await mem1.add("persistent entry");
        // Reopen
        const mem2 = await Memory.withConfig({ storage: "indexeddb", db_name: dbName });
        const c = await mem2.count();
        if (c < 1) throw new Error(`expected >= 1 after reopen, got ${c}`);
    });

    await test("IndexedDB: reset", async () => {
        const mem = await Memory.withConfig({ storage: "indexeddb", db_name: "crud-idb-reset" });
        await mem.add("a");
        await mem.add("b");
        await mem.reset();
        const c = await mem.count();
        if (c !== 0) throw new Error(`count: ${c}`);
    });

    // --- Summary ---
    const total = passed + failed;
    appendLog("crudOutput", "");
    appendLog("crudOutput",
        `Results: ${passed} passed, ${failed} failed, ${total} total`,
        failed > 0 ? "fail" : "pass"
    );

    document.getElementById("crudPassed").textContent = passed;
    document.getElementById("crudFailed").textContent = failed;
    document.getElementById("crudTotal").textContent = total;

    btn.disabled = false;
}

// ---------------------------------------------------------------------------
// Benchmark Suite
// ---------------------------------------------------------------------------

async function runBenchmarks() {
    const btn = document.getElementById("runBenchBtn");
    btn.disabled = true;
    clearConsole("benchOutput");
    appendLog("benchOutput", "Loading WASM module...");

    if (!await ensureWasm()) {
        fail("benchOutput", "module load", "Failed to load WASM module");
        btn.disabled = false;
        return;
    }
    appendLog("benchOutput", "WASM module loaded.\n");

    const tableBody = document.getElementById("perfTableBody");
    tableBody.innerHTML = "";
    document.getElementById("perfTable").classList.remove("hidden");

    const results = [];

    function recordBench(name, totalMs, ops) {
        const perOp = ops > 0 ? totalMs / ops : totalMs;
        results.push({ name, totalMs, perOp, ops });
        appendLog("benchOutput",
            `  ${name}: ${totalMs.toFixed(2)}ms total, ${perOp.toFixed(3)}ms/op (${ops} ops)`,
            "metric"
        );
        const row = document.createElement("tr");
        row.innerHTML = `<td>${name}</td><td>${totalMs.toFixed(2)}</td><td>${perOp.toFixed(3)}</td>`;
        tableBody.appendChild(row);
    }

    function genContent(i) {
        return `Benchmark item ${i}: unique sentence for embedding vector generation in performance tests.`;
    }

    // Bench: construction
    appendLog("benchOutput", "--- Construction ---", "info");
    {
        const n = 100;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) { new Memory(); }
        recordBench("Memory::new() x100", performance.now() - t0, n);
    }

    // Bench: add x100
    appendLog("benchOutput", "\n--- add() ---", "info");
    {
        const mem = new Memory();
        const n = 100;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) { await mem.add(genContent(i)); }
        recordBench("add() x100", performance.now() - t0, n);
    }

    // Bench: add x500
    {
        const mem = new Memory();
        const n = 500;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) { await mem.add(genContent(i)); }
        recordBench("add() x500", performance.now() - t0, n);
    }

    // Bench: search over 100 items
    appendLog("benchOutput", "\n--- search() ---", "info");
    {
        const mem = new Memory();
        for (let i = 0; i < 100; i++) { await mem.add(genContent(i)); }
        const n = 10;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) {
            await mem.search("benchmark performance test", { limit: 10 });
        }
        recordBench("search() x10 over 100 items", performance.now() - t0, n);
    }

    // Bench: search over 500 items
    {
        const mem = new Memory();
        for (let i = 0; i < 500; i++) { await mem.add(genContent(i)); }
        const n = 5;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) {
            await mem.search("benchmark performance test", { limit: 10 });
        }
        recordBench("search() x5 over 500 items", performance.now() - t0, n);
    }

    // Bench: get x100
    appendLog("benchOutput", "\n--- get() ---", "info");
    {
        const mem = new Memory();
        const ids = [];
        for (let i = 0; i < 100; i++) {
            const b = await mem.add(genContent(i));
            ids.push(b.id);
        }
        const t0 = performance.now();
        for (const id of ids) { await mem.get(id); }
        recordBench("get() x100", performance.now() - t0, ids.length);
    }

    // Bench: getAll with 500 items
    appendLog("benchOutput", "\n--- getAll() / reset() ---", "info");
    {
        const mem = new Memory();
        for (let i = 0; i < 500; i++) { await mem.add(genContent(i)); }
        const t0 = performance.now();
        await mem.getAll();
        recordBench("getAll() with 500 items", performance.now() - t0, 1);
    }

    // Bench: reset with 500 items
    {
        const mem = new Memory();
        for (let i = 0; i < 500; i++) { await mem.add(genContent(i)); }
        const t0 = performance.now();
        await mem.reset();
        recordBench("reset() with 500 items", performance.now() - t0, 1);
    }

    appendLog("benchOutput", "\nBenchmarks complete.", "pass");
    btn.disabled = false;
}

// ---------------------------------------------------------------------------
// Interactive Demo
// ---------------------------------------------------------------------------

async function initDemo() {
    if (!await ensureWasm()) return;
    if (!demoMemory) {
        demoMemory = new Memory();
    }
    updateDemoCount();
}

async function updateDemoCount() {
    if (!demoMemory) return;
    const c = await demoMemory.count();
    document.getElementById("demoCount").textContent = `Entries: ${c}`;
}

async function demoAdd() {
    await initDemo();
    const input = document.getElementById("demoAddInput");
    const text = input.value.trim();
    if (!text) return;

    try {
        const bullet = await demoMemory.add(text);
        input.value = "";
        updateDemoCount();

        const list = document.getElementById("demoResults");
        const li = document.createElement("li");
        li.innerHTML = `<span>${escapeHtml(bullet.content)}</span><span class="score">id: ${bullet.id.substring(0, 8)}...</span>`;
        list.prepend(li);
    } catch (e) {
        alert("Error adding: " + e.message);
    }
}

async function demoSearch() {
    await initDemo();
    const input = document.getElementById("demoSearchInput");
    const query = input.value.trim();
    if (!query) return;

    try {
        const results = await demoMemory.search(query, { limit: 10 });
        const list = document.getElementById("demoResults");
        list.innerHTML = "";

        if (results.length === 0) {
            const li = document.createElement("li");
            li.textContent = "No results found.";
            list.appendChild(li);
            return;
        }

        for (const r of results) {
            const li = document.createElement("li");
            li.innerHTML = `<span>${escapeHtml(r.content)}</span><span class="score">score: ${r.score.toFixed(4)}</span>`;
            list.appendChild(li);
        }
    } catch (e) {
        alert("Error searching: " + e.message);
    }
}

async function demoShowAll() {
    await initDemo();
    try {
        const all = await demoMemory.getAll();
        const list = document.getElementById("demoResults");
        list.innerHTML = "";

        if (!all || all.length === 0) {
            const li = document.createElement("li");
            li.textContent = "No entries stored.";
            list.appendChild(li);
            return;
        }

        for (const b of all) {
            const li = document.createElement("li");
            li.innerHTML = `<span>${escapeHtml(b.content)}</span><span class="score">id: ${b.id.substring(0, 8)}...</span>`;
            list.appendChild(li);
        }
    } catch (e) {
        alert("Error: " + e.message);
    }
}

async function demoReset() {
    await initDemo();
    await demoMemory.reset();
    updateDemoCount();
    document.getElementById("demoResults").innerHTML = "";
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

// ---------------------------------------------------------------------------
// Expose to global scope for onclick handlers
// ---------------------------------------------------------------------------

window.runCrudTests = runCrudTests;
window.runBenchmarks = runBenchmarks;
window.demoAdd = demoAdd;
window.demoSearch = demoSearch;
window.demoShowAll = demoShowAll;
window.demoReset = demoReset;
window.clearConsole = clearConsole;
