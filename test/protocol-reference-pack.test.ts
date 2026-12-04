import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import type { NarrativeProtocolReferenceSelectionContext } from "../src/protocol/NarrativeProtocolDriver.js";
import { buildProtocolIndex } from "../src/protocol/build-protocol-index.js";
import { createFileProtocolReferenceBundle, hashProtocolContent, readProtocolIndex } from "../src/protocol/protocol-reference-pack.js";

test("DDP reference pack indexes the maturity dictionary and loads traceable relevant excerpts", () => {
  const protocolDirectory = path.resolve(process.cwd(), "protocols", "ddp");
  const index = readProtocolIndex(path.join(protocolDirectory, "index.json"));
  const sources = index.来源文档.map((name) =>
    readFileSync(path.join(protocolDirectory, "sources", name), "utf8").replace(/\r\n?/gu, "\n"),
  );

  assert.equal(index.协议编号, "ddp");
  assert.match(index.生成说明 ?? "", /来源文档/u);
  assert.equal(index.来源文档.includes("动域探针-行业成熟度字典.txt"), true);
  assert.equal(index.内容单元.length, 23);
  assert.equal(index.内容单元.every((unit) => sources.some((source) => source.includes(unit.原文))), true);

  const temporaryDirectory = mkdtempSync(path.join(os.tmpdir(), "ddp-reference-pack-"));
  try {
    const usagePath = path.join(temporaryDirectory, "usage.json");
    const bundle = createFileProtocolReferenceBundle({
      indexPath: path.join(protocolDirectory, "index.json"),
      usagePath,
    });
    const software = bundle.catalog.find((entry) => entry.title === "互联网/软件产品");
    assert.ok(software);
    const context: NarrativeProtocolReferenceSelectionContext = {
      inputKind: "current_signal",
      query: "我做的互联网软件产品现在是 Demo/MVP，功能基本实现，但还没有真实用户验证和持续运营数据，当前成熟度应如何判断？",
      spaceId: "ddp-space",
      protocolId: "ddp",
      protocolVersion: "1",
      state: {} as NarrativeProtocolReferenceSelectionContext["state"],
    };

    const selectedIds = bundle.select?.(context) ?? [];
    assert.ok(selectedIds.includes(software.id));
    assert.ok(selectedIds.length <= 3);
    const loaded = bundle.load(selectedIds);
    assert.equal(loaded.length, selectedIds.length);
    const softwareExcerpt = loaded.find((unit) => unit.id === software.id);
    assert.ok(softwareExcerpt?.content.includes("互联网/软件产品"));
    assert.ok(softwareExcerpt?.summary.includes("来源：动域探针-行业成熟度字典.txt"));
    assert.equal(softwareExcerpt?.contentHash, hashProtocolContent(softwareExcerpt?.content ?? ""));
    assert.equal(loaded.some((unit) => unit.id === "ddp.unknown"), false);

    const usage = JSON.parse(readFileSync(usagePath, "utf8")) as { 调用次数: Record<string, number> };
    assert.equal(usage.调用次数[software.id], 1);
    bundle.load([software.id]);
    const updatedUsage = JSON.parse(readFileSync(usagePath, "utf8")) as { 调用次数: Record<string, number> };
    assert.equal(updatedUsage.调用次数[software.id], 2);
  } finally {
    rmSync(temporaryDirectory, { recursive: true, force: true });
  }
});

test("protocol index builder keeps large markdown sections traceable while splitting them", () => {
  const temporaryDirectory = mkdtempSync(path.join(os.tmpdir(), "protocol-index-builder-"));
  try {
    const sourceDirectory = path.join(temporaryDirectory, "sources");
    mkdirSync(sourceDirectory, { recursive: true });
    const paragraphs = Array.from({ length: 40 }, (_, index) => `第 ${index + 1} 个观察位置：${"开放处境与实践依据。".repeat(35)}`);
    writeFileSync(path.join(sourceDirectory, "长材料.md"), `# 持续实践\n\n${paragraphs.join("\n\n")}\n`, "utf8");
    const indexPath = buildProtocolIndex("test", temporaryDirectory);
    const index = readProtocolIndex(indexPath);

    assert.ok(index.内容单元.length > 1);
    assert.equal(index.内容单元.every((unit) => unit.原文.length <= 3000), true);
    assert.equal(index.内容单元.every((unit) => unit.章节路径.includes("持续实践")), true);
    assert.equal(index.内容单元.every((unit) => unit.章节路径.some((part) => part.startsWith("片段"))), true);
  } finally {
    rmSync(temporaryDirectory, { recursive: true, force: true });
  }
});
