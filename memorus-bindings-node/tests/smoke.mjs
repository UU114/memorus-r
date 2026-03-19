// Smoke test for memorus-r Node.js bindings.
// Run after `napi build`: node tests/smoke.mjs

import { Memory } from '../index.js';
import assert from 'node:assert';
import { describe, it } from 'node:test';

describe('Memory smoke test', () => {
  it('should construct with defaults', () => {
    const memory = new Memory();
    assert.ok(memory);
  });

  it('should add and search', async () => {
    const memory = new Memory();
    const result = await memory.add('Rust ownership ensures memory safety');
    assert.ok(result.results);
    assert.ok(result.results.length > 0);
    assert.ok(result.results[0].id);
    assert.strictEqual(typeof result.results[0].id, 'string');

    const results = await memory.search('memory safety');
    assert.ok(Array.isArray(results));
    assert.ok(results.length > 0);
    assert.ok(typeof results[0].memory === 'string');
    assert.ok(typeof results[0].score === 'number');
  });

  it('should CRUD lifecycle', async () => {
    const memory = new Memory();

    // Add
    const added = await memory.add('test content');
    assert.ok(added.results[0].id);
    const id = added.results[0].id;

    // Get
    const bullet = await memory.get(id);
    assert.ok(bullet);
    assert.strictEqual(bullet.content, 'test content');

    // Update
    await memory.update(id, 'updated content');
    const updated = await memory.get(id);
    assert.strictEqual(updated.content, 'updated content');

    // GetAll
    const all = await memory.getAll();
    assert.ok(all.length >= 1);

    // Count
    const count = await memory.count();
    assert.ok(count >= 1);

    // History
    const history = await memory.history(id);
    assert.ok(Array.isArray(history));

    // Delete
    await memory.delete(id);
    const deleted = await memory.get(id);
    assert.strictEqual(deleted, null);

    // Reset
    await memory.add('temp');
    await memory.reset();
    const afterReset = await memory.getAll();
    assert.strictEqual(afterReset.length, 0);
  });
});
