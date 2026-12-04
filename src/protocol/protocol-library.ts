import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";

import { buildProtocolIndex } from "./build-protocol-index.js";
import { readProtocolIndex } from "./protocol-reference-pack.js";

const maximumDocumentBytes = 8 * 1024 * 1024;
const supportedProtocols = [{ id: "ddp", name: "DDP 动域探针", version: "1" }] as const;

export interface ProtocolLibraryOptions {
  readonly protocolsRoot: string;
}

export interface ProtocolDocumentSummary {
  readonly name: string;
  readonly bytes: number;
  readonly indexedUnits: number;
  readonly modifiedAt: number;
}

export class ProtocolLibrary {
  private readonly root: string;

  constructor(options: ProtocolLibraryOptions) {
    this.root = path.resolve(options.protocolsRoot);
  }

  list(): unknown[] {
    return supportedProtocols.map((protocol) => {
      const directory = this.directory(protocol.id);
      const index = this.readIndex(protocol.id);
      return {
        ...protocol,
        revision: revisionOf(index),
        indexedUnits: index.内容单元.length,
        documents: this.documents(protocol.id),
        description: this.readDescription(protocol.id),
      };
    });
  }

  detail(protocolId: string): Record<string, unknown> {
    const protocol = this.requireProtocol(protocolId);
    const index = this.readIndex(protocolId);
    return {
      ...protocol,
      revision: revisionOf(index),
      indexedUnits: index.内容单元.length,
      documents: this.documents(protocolId),
      description: this.readDescription(protocolId),
      history: this.history(protocolId),
    };
  }

  document(protocolId: string, fileName: string): Record<string, unknown> {
    this.requireProtocol(protocolId);
    const safeName = validateDocumentName(fileName);
    const index = this.readIndex(protocolId);
    const sourcePath = path.join(this.directory(protocolId), "sources", safeName);
    const content = readFileSync(sourcePath, "utf8");
    const sections = index.内容单元.filter((unit) => unit.来源文件 === safeName).map((unit) => ({
      id: unit.id,
      title: unit.标题,
      summary: unit.摘要,
      chapterPath: unit.章节路径,
      content: unit.原文,
      contentHash: unit.内容哈希,
    }));
    return { name: safeName, content, sections, revision: revisionOf(index) };
  }

  upload(protocolId: string, fileName: string, content: string, replace = false): Record<string, unknown> {
    this.requireProtocol(protocolId);
    const safeName = validateDocumentName(fileName);
    if (typeof content !== "string" || Buffer.byteLength(content, "utf8") === 0) throw new Error("文档内容不能为空");
    if (Buffer.byteLength(content, "utf8") > maximumDocumentBytes) throw new Error("文档超过 8 MiB 限制");
    const directory = this.directory(protocolId);
    const sourceDirectory = path.join(directory, "sources");
    mkdirSync(sourceDirectory, { recursive: true });
    const destination = path.join(sourceDirectory, safeName);
    if (existsSync(destination) && !replace) throw new Error("同名文档已存在；请确认替换");
    return this.updateIndex(protocolId, (stagedSources) => writeFileSync(path.join(stagedSources, safeName), content, "utf8"), safeName);
  }

  delete(protocolId: string, fileName: string): Record<string, unknown> {
    this.requireProtocol(protocolId);
    const safeName = validateDocumentName(fileName);
    const sourcePath = path.join(this.directory(protocolId), "sources", safeName);
    if (!existsSync(sourcePath)) throw new Error("找不到该来源文档");
    return this.updateIndex(protocolId, (stagedSources) => rmSync(path.join(stagedSources, safeName), { force: true }), safeName);
  }

  private updateIndex(protocolId: string, change: (stagedSources: string) => void, changedDocument: string): Record<string, unknown> {
    const directory = this.directory(protocolId);
    const sources = path.join(directory, "sources");
    const staging = path.join(directory, `.staging-${process.pid}-${Date.now()}`);
    const stagedSources = path.join(staging, "sources");
    mkdirSync(stagedSources, { recursive: true });
    mkdirSync(staging, { recursive: true });
    if (existsSync(sources)) {
      for (const entry of readdirSync(sources, { withFileTypes: true })) {
        if (entry.isFile() && /\.(?:md|txt)$/iu.test(entry.name)) copyFileSync(path.join(sources, entry.name), path.join(stagedSources, entry.name));
      }
    }
    change(stagedSources);
    const stagedIndexPath = buildProtocolIndex(protocolId, staging, path.join(staging, "index.json"));
    const nextIndex = readProtocolIndex(stagedIndexPath);
    const currentIndexPath = path.join(directory, "index.json");
    const previousIndex = existsSync(currentIndexPath) ? readProtocolIndex(currentIndexPath) : undefined;
    if (previousIndex) this.saveSnapshot(protocolId, previousIndex, sources);
    this.saveSnapshot(protocolId, nextIndex, stagedSources);

    mkdirSync(sources, { recursive: true });
    for (const entry of readdirSync(sources, { withFileTypes: true })) {
      if (entry.isFile() && /\.(?:md|txt)$/iu.test(entry.name) && !existsSync(path.join(stagedSources, entry.name))) rmSync(path.join(sources, entry.name));
    }
    for (const entry of readdirSync(stagedSources, { withFileTypes: true })) {
      if (entry.isFile()) {
        const destination = path.join(sources, entry.name);
        const temporary = `${destination}.${process.pid}.tmp`;
        copyFileSync(path.join(stagedSources, entry.name), temporary);
        renameSync(temporary, destination);
      }
    }
    const temporaryIndex = `${currentIndexPath}.${process.pid}.tmp`;
    copyFileSync(stagedIndexPath, temporaryIndex);
    const previousTemporary = `${currentIndexPath}.${process.pid}.previous`;
    rmSync(previousTemporary, { force: true });
    renameSync(temporaryIndex, previousTemporary);
    if (existsSync(currentIndexPath)) rmSync(currentIndexPath);
    renameSync(previousTemporary, currentIndexPath);
    this.writeManifest(protocolId, nextIndex, changedDocument, previousIndex);
    rmSync(staging, { recursive: true, force: true });
    return {
      revision: revisionOf(nextIndex),
      indexedUnits: nextIndex.内容单元.length,
      documents: this.documents(protocolId),
      changedDocument,
    };
  }

  private saveSnapshot(protocolId: string, index: ReturnType<typeof readProtocolIndex>, sources: string): void {
    const revisionDirectory = path.join(this.directory(protocolId), "revisions", revisionOf(index));
    if (existsSync(path.join(revisionDirectory, "index.json"))) return;
    mkdirSync(path.join(revisionDirectory, "sources"), { recursive: true });
    writeFileSync(path.join(revisionDirectory, "index.json"), `${JSON.stringify(index, null, 2)}\n`, "utf8");
    if (!existsSync(sources)) return;
    for (const name of index.来源文档) {
      const source = path.join(sources, name);
      if (existsSync(source)) copyFileSync(source, path.join(revisionDirectory, "sources", name));
    }
  }

  private writeManifest(
    protocolId: string,
    index: ReturnType<typeof readProtocolIndex>,
    changedDocument: string,
    previousIndex?: ReturnType<typeof readProtocolIndex>,
  ): void {
    const directory = this.directory(protocolId);
    const manifestPath = path.join(directory, "manifest.json");
    let previous: { history?: unknown[] } = {};
    if (existsSync(manifestPath)) {
      try { previous = JSON.parse(readFileSync(manifestPath, "utf8")) as { history?: unknown[] }; } catch { previous = {}; }
    }
    const history = Array.isArray(previous.history) ? previous.history : [];
    if (previousIndex && !history.some((entry) => typeof entry === "object" && entry !== null &&
      "revision" in entry && entry.revision === revisionOf(previousIndex))) {
      history.push({ revision: revisionOf(previousIndex), changedAt: Date.now(), changedDocument: "更新前版本", documentNames: previousIndex.来源文档 });
    }
    history.push({ revision: revisionOf(index), changedAt: Date.now(), changedDocument, documentNames: index.来源文档 });
    const temporary = `${manifestPath}.${process.pid}.tmp`;
    writeFileSync(temporary, `${JSON.stringify({ currentRevision: revisionOf(index), history }, null, 2)}\n`, "utf8");
    if (existsSync(manifestPath)) rmSync(manifestPath);
    renameSync(temporary, manifestPath);
  }

  private documents(protocolId: string): ProtocolDocumentSummary[] {
    const directory = path.join(this.directory(protocolId), "sources");
    if (!existsSync(directory)) return [];
    const index = this.readIndex(protocolId);
    const counts = new Map<string, number>();
    for (const unit of index.内容单元) counts.set(unit.来源文件, (counts.get(unit.来源文件) ?? 0) + 1);
    return readdirSync(directory, { withFileTypes: true }).filter((entry) => entry.isFile() && /\.(?:md|txt)$/iu.test(entry.name)).map((entry) => {
      const stat = statSync(path.join(directory, entry.name));
      return { name: entry.name, bytes: stat.size, indexedUnits: counts.get(entry.name) ?? 0, modifiedAt: stat.mtimeMs };
    }).sort((left, right) => left.name.localeCompare(right.name));
  }

  private history(protocolId: string): unknown[] {
    const manifestPath = path.join(this.directory(protocolId), "manifest.json");
    if (!existsSync(manifestPath)) return [];
    try {
      const parsed = JSON.parse(readFileSync(manifestPath, "utf8")) as { history?: unknown[] };
      return Array.isArray(parsed.history) ? parsed.history.slice().reverse() : [];
    } catch { return []; }
  }

  private readDescription(protocolId: string): string {
    const filePath = path.join(this.directory(protocolId), "协议说明.md");
    return existsSync(filePath) ? readFileSync(filePath, "utf8") : "暂无协议说明";
  }

  private readIndex(protocolId: string) {
    return readProtocolIndex(path.join(this.directory(protocolId), "index.json"));
  }

  private directory(protocolId: string): string {
    this.requireProtocol(protocolId);
    return path.join(this.root, protocolId);
  }

  private requireProtocol(protocolId: string) {
    const protocol = supportedProtocols.find((entry) => entry.id === protocolId);
    if (!protocol) throw new Error("未知或不可管理的叙事协议");
    return protocol;
  }
}

function revisionOf(index: { 协议编号: string; 协议版本: string; 来源文档: readonly string[]; 内容单元: readonly { 内容哈希: string }[] }): string {
  const digest = createHash("sha256").update(JSON.stringify(index)).digest("hex");
  return digest.slice(0, 24);
}

function validateDocumentName(fileName: string): string {
  const normalized = fileName.normalize("NFC");
  if (normalized !== path.basename(normalized) || normalized.includes("/") || normalized.includes("\\") ||
    normalized.startsWith(".") || !/^[\p{L}\p{N}][\p{L}\p{N} ._()（）-]{0,179}\.(?:md|txt)$/iu.test(normalized)) {
    throw new Error("文件名仅支持不含路径的 .md 或 .txt 文档");
  }
  return normalized;
}
