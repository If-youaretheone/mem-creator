import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import type { NarrativeProtocolReferenceSelectionContext } from "../src/protocol/NarrativeProtocolDriver.js";
import { buildProtocolIndex } from "../src/protocol/build-protocol-index.js";
import { ProtocolLibrary } from "../src/protocol/protocol-library.js";
import { createFileProtocolReferenceBundle, readProtocolIndex } from "../src/protocol/protocol-reference-pack.js";

test("web protocol library publishes indexed documents and preserves in-flight reference revisions", () => {
  const root = mkdtempSync(path.join(os.tmpdir(), "protocol-library-"));
  try {
    const protocolDirectory = path.join(root, "ddp");
    const sources = path.join(protocolDirectory, "sources");
    mkdirSync(sources, { recursive: true });
    writeFileSync(path.join(sources, "工作阶段.txt"), '    "产品研发": {\n        "阶段": "概念验证 → 用户试用"\n    },\n', "utf8");
    writeFileSync(path.join(protocolDirectory, "协议说明.md"), "# DDP\n", "utf8");
    buildProtocolIndex("ddp", protocolDirectory);

    const library = new ProtocolLibrary({ protocolsRoot: root });
    const bundle = createFileProtocolReferenceBundle({
      indexPath: path.join(protocolDirectory, "index.json"),
      revisionsPath: path.join(protocolDirectory, "revisions"),
      usagePath: path.join(root, "usage.json"),
    });
    const context: NarrativeProtocolReferenceSelectionContext = {
      inputKind: "current_signal",
      query: "产品研发概念验证与用户试用阶段",
      spaceId: "ddp-space",
      protocolId: "ddp",
      protocolVersion: "1",
      state: {} as NarrativeProtocolReferenceSelectionContext["state"],
    };
    const oldReferences = bundle.select?.(context) ?? [];
    assert.equal(oldReferences.length, 1);
    const oldRevision = readProtocolIndex(path.join(protocolDirectory, "index.json"));

    library.upload("ddp", "工作阶段.txt", '    "产品研发": {\n        "阶段": "持续运营 → 迭代优化"\n    },\n', true);
    const newReferences = bundle.select?.(context) ?? [];
    assert.equal(newReferences.length, 1);
    assert.notEqual(newReferences[0], oldReferences[0]);

    const oldExcerpt = bundle.load(oldReferences)[0];
    const newExcerpt = bundle.load(newReferences)[0];
    assert.match(oldExcerpt?.content ?? "", /用户试用/u);
    assert.match(newExcerpt?.content ?? "", /持续运营/u);
    assert.ok(readFileSync(path.join(protocolDirectory, "revisions", revision(oldRevision), "sources", "工作阶段.txt"), "utf8").includes("用户试用"));
    assert.equal((library.detail("ddp").history as unknown[]).length, 2);
    assert.equal((library.list()[0] as { documents: unknown[] }).documents.length, 1);

    library.delete("ddp", "工作阶段.txt");
    assert.equal((library.detail("ddp").documents as unknown[]).length, 0);
    assert.equal(readProtocolIndex(path.join(protocolDirectory, "index.json")).内容单元.length, 0);
    assert.equal(bundle.load(oldReferences)[0]?.content.includes("用户试用"), true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("protocol library rejects unsafe filenames and unconfirmed replacement", () => {
  const root = mkdtempSync(path.join(os.tmpdir(), "protocol-library-validation-"));
  try {
    const protocolDirectory = path.join(root, "ddp");
    mkdirSync(path.join(protocolDirectory, "sources"), { recursive: true });
    buildProtocolIndex("ddp", protocolDirectory);
    const library = new ProtocolLibrary({ protocolsRoot: root });
    assert.throws(() => library.upload("ddp", "../escape.txt", "content"), /文件名/u);
    library.upload("ddp", "资料.md", "# 初稿\n\n内容\n");
    assert.throws(() => library.upload("ddp", "资料.md", "# 新稿\n\n内容\n"), /同名/u);
    assert.equal(readFileSync(path.join(protocolDirectory, "sources", "资料.md"), "utf8"), "# 初稿\n\n内容\n");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

function revision(index: ReturnType<typeof readProtocolIndex>): string {
  return createHash("sha256").update(JSON.stringify(index)).digest("hex").slice(0, 24);
}
