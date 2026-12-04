import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

import { hashProtocolContent } from "./protocol-reference-pack.js";

interface IndexedUnit {
  id: string;
  标题: string;
  摘要: string;
  来源文件: string;
  章节路径: string[];
  原文: string;
  内容哈希: string;
  版本: string;
}

interface ProtocolSection {
  title: string;
  sourceFile: string;
  sectionPath: string[];
  content: string;
}

export function buildProtocolIndex(protocolId: string, protocolDirectory: string, outputPath = path.join(protocolDirectory, "index.json")): string {
  const sourceDirectory = path.join(protocolDirectory, "sources");
  const files = readdirSync(sourceDirectory, { withFileTypes: true })
    .filter((entry) => entry.isFile() && /\.(md|txt)$/iu.test(entry.name))
    .map((entry) => entry.name)
    .sort((left, right) => left.localeCompare(right));
  const units = files.flatMap((file) => splitDocument(file, readFileSync(path.join(sourceDirectory, file), "utf8")));
  const indexedUnits = units.map((unit, index): IndexedUnit => ({
    id: `${protocolId}.材料.${String(index + 1).padStart(3, "0")}`,
    标题: unit.title,
    摘要: `${unit.title}相关的原文参考材料。`,
    来源文件: unit.sourceFile,
    章节路径: unit.sectionPath,
    原文: unit.content,
    内容哈希: hashProtocolContent(unit.content),
    版本: "1",
  }));
  const document = {
    协议编号: protocolId,
    协议版本: "1",
    生成说明: "由来源文档按章节生成；内容保留原文，按当前处境选择披露。",
    来源文档: files,
    内容单元: indexedUnits,
  };
  writeFileSync(outputPath, `${JSON.stringify(document, null, 2)}\n`, "utf8");
  return outputPath;
}

function splitDocument(sourceFile: string, content: string): ProtocolSection[] {
  const dictionarySections = splitDictionary(sourceFile, content);
  const markdownSections = dictionarySections.length > 0 ? [] : splitMarkdown(sourceFile, content);
  const sections = dictionarySections.length > 0 ? dictionarySections
    : markdownSections.length > 0 ? markdownSections
      : splitParagraphs(sourceFile, content);
  return splitLongSections(sections);
}

function splitLongSections(sections: readonly ProtocolSection[]): ProtocolSection[] {
  const maximumCharacters = 3000;
  return sections.flatMap((section) => {
    const paragraphs = section.content.split(/\n{2,}/u).map((part) => part.trim()).filter(Boolean);
    const pieces: string[] = [];
    let current = "";
    const flush = () => {
      if (current) pieces.push(current);
      current = "";
    };
    for (const paragraph of paragraphs) {
      const fragments: string[] = [];
      const characters = [...paragraph];
      for (let offset = 0; offset < characters.length; offset += maximumCharacters) {
        fragments.push(characters.slice(offset, offset + maximumCharacters).join(""));
      }
      for (const fragment of fragments) {
        if (current && current.length + fragment.length + 2 > maximumCharacters) flush();
        current = current ? `${current}\n\n${fragment}` : fragment;
      }
    }
    flush();
    if (pieces.length <= 1) return [{ ...section, content: pieces[0] ?? section.content }];
    return pieces.map((content, index) => {
      const part = `片段 ${index + 1}`;
      return {
        ...section,
        title: `${section.title} · ${part}`,
        sectionPath: [...section.sectionPath, part],
        content,
      };
    });
  });
}

function splitDictionary(sourceFile: string, content: string) {
  const lines = content.replace(/\r\n?/gu, "\n").split("\n");
  const output: Array<{ title: string; sourceFile: string; sectionPath: string[]; content: string }> = [];
  let start = -1;
  let title = "";
  for (let index = 0; index < lines.length; index++) {
    const match = /^\s{4}"([^"\n]+)":\s*\{/u.exec(lines[index] ?? "");
    if (match) {
      if (start >= 0) addDictionarySection(output, sourceFile, title, lines.slice(start, index));
      start = index;
      title = match[1] ?? "未命名章节";
      continue;
    }
    if (start >= 0 && /^\s{4}\},?\s*$/u.test(lines[index] ?? "")) {
      addDictionarySection(output, sourceFile, title, lines.slice(start, index + 1));
      start = -1;
    }
  }
  if (start >= 0) addDictionarySection(output, sourceFile, title, lines.slice(start));
  return output;
}

function addDictionarySection(
  output: Array<{ title: string; sourceFile: string; sectionPath: string[]; content: string }>,
  sourceFile: string,
  title: string,
  lines: readonly string[],
) {
  const section = lines.join("\n").trim();
  if (section) output.push({ title, sourceFile, sectionPath: [title], content: section });
}

function splitMarkdown(sourceFile: string, content: string) {
  const output: Array<{ title: string; sourceFile: string; sectionPath: string[]; content: string }> = [];
  const headings: string[] = [];
  let currentTitle = path.basename(sourceFile, path.extname(sourceFile));
  let body: string[] = [];
  const flush = () => {
    const section = body.join("\n").trim();
    if (section) output.push({ title: currentTitle, sourceFile, sectionPath: [...headings], content: section });
    body = [];
  };
  for (const line of content.replace(/\r\n?/gu, "\n").split("\n")) {
    const match = /^(#{1,6})\s+(.+?)\s*#*$/u.exec(line);
    if (!match) {
      body.push(line);
      continue;
    }
    flush();
    const level = match[1]?.length ?? 1;
    const heading = match[2] ?? "未命名章节";
    headings.splice(level - 1);
    headings[level - 1] = heading;
    currentTitle = heading;
  }
  flush();
  return output;
}

function splitParagraphs(sourceFile: string, content: string) {
  return content.split(/\n\s*\n/u).map((paragraph, index) => paragraph.trim()).filter(Boolean).map((paragraph, index) => ({
    title: `第 ${index + 1} 段`,
    sourceFile,
    sectionPath: [`第 ${index + 1} 段`],
    content: paragraph,
  }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const protocolId = process.argv[2] ?? "ddp";
  const protocolDirectory = path.resolve(process.cwd(), "protocols", protocolId);
  const outputPath = buildProtocolIndex(protocolId, protocolDirectory);
  process.stdout.write(`已生成协议索引：${outputPath}\n`);
}
