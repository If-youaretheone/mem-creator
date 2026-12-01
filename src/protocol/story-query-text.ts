import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { validateStoryQueryBudget, validateStoryQueryCondition } from "./story-query-schema.js";
import type { StoryQueryBudget, StoryQueryCondition, StoryQueryTextResult, StoryQueryTextRow } from "./story-query-types.js";

export async function matchStoryQueryText(input: {
  condition: StoryQueryCondition;
  rows: readonly StoryQueryTextRow[];
  budget: StoryQueryBudget;
  rgPath?: string;
  platform?: NodeJS.Platform;
  backendPaths?: Partial<Record<"rg" | "grep" | "powershell", string>>;
}): Promise<StoryQueryTextResult> {
  const started = performance.now();
  try {
    validateStoryQueryBudget(input.budget);
    validateStoryQueryCondition(input.condition, input.budget);
  } catch (error) {
    return empty("invalid", "none", started, error instanceof Error ? error.message : "invalid_query");
  }

  const rows = input.rows.filter((row) => input.condition.fields.includes(row.field)).map((row) => ({ ...row, text: normalize(row.text) }));
  const inputBytes = rows.reduce((sum, row) => sum + Buffer.byteLength(row.text) + 1, 0);
  if (inputBytes > input.budget.maxInputBytes) return empty("incomplete", "none", started, "input_budget_exhausted", inputBytes);
  if (rows.length === 0) return { status: "complete", matchedRefs: [], costs: { inputBytes: 0, outputBytes: 0, elapsedMs: elapsed(started), engine: "literal_fallback" } };

  const platform = input.platform ?? process.platform;
  const backends = input.rgPath
    ? [{ kind: "rg" as const, executable: input.rgPath }]
    : storyTextBackendOrder(platform).map((kind) => ({ kind, executable: input.backendPaths?.[kind] ?? kind }));
  let execution: Awaited<ReturnType<typeof runTextCommand>> | undefined;
  let engine: StoryQueryTextResult["costs"]["engine"] = "none";
  for (const backend of backends) {
    if (!supportsBackendCondition(backend.kind, input.condition)) continue;
    execution = await runTextCommand(backend.kind, backend.executable, input.condition, rows, input.budget.maxTimeMs, inputBytes);
    if (execution.kind !== "unavailable") { engine = backend.kind; break; }
  }
  if (execution?.kind === "unavailable" && input.condition.mode === "literal" && input.condition.patterns.length > 0) {
    const patterns = input.condition.patterns;
    const matched = rows.filter((row) => patterns.some((pattern) => row.text.includes(normalize(pattern))));
    return { status: "complete", matchedRefs: uniqueRefs(matched), costs: { inputBytes, outputBytes: 0, elapsedMs: elapsed(started), engine: "literal_fallback" } };
  }
  if (execution?.kind === "unavailable" || execution === undefined) return empty("capability_unavailable", "none", started, "text_search_backend_unavailable_or_unsupported", inputBytes);
  if (execution?.kind === "timeout") return empty("incomplete", engine, started, "time_budget_exhausted", inputBytes);
  if (!execution || execution.kind !== "result") return empty("incomplete", engine, started, "text_search_backend_failed", inputBytes);
  if (execution.outputBytes > input.budget.maxOutputBytes) return empty("incomplete", engine, started, "output_budget_exhausted", inputBytes, execution.outputBytes);
  if (execution.exitCode !== 0 && execution.exitCode !== 1) return empty("incomplete", engine, started, `text_search_exit_${execution.exitCode}`, inputBytes, execution.outputBytes);

  const matchedIndexes = new Set(execution.lines.map((line) => Number(line) - 1).filter((index) => Number.isSafeInteger(index) && index >= 0 && index < rows.length));
  return {
    status: "complete",
    matchedRefs: uniqueRefs([...matchedIndexes].map((index) => rows[index]!)),
    costs: { inputBytes, outputBytes: execution.outputBytes, elapsedMs: elapsed(started), engine },
  };
}

async function runTextCommand(kind: "rg" | "grep" | "powershell", executable: string, condition: StoryQueryCondition, rows: readonly StoryQueryTextRow[], timeoutMs: number, inputBytes: number): Promise<
  | { kind: "result"; exitCode: number; lines: string[]; outputBytes: number }
  | { kind: "unavailable" }
  | { kind: "timeout" }
  | { kind: "error"; reason: string }
> {
  let temporaryDirectory: string | undefined;
  try {
    let powershellScript: string | undefined;
    let args: string[];
    if (kind === "powershell") {
      temporaryDirectory = await mkdtemp(path.join(os.tmpdir(), "mem-story-query-"));
      const inputPath = path.join(temporaryDirectory, "rows.txt");
      await writeFile(inputPath, `${rows.map((row) => row.text).join("\n")}\n`, "utf8");
      const encodedPatterns = Buffer.from(JSON.stringify(condition.patterns), "utf8").toString("base64");
      const script = [
        `$patterns = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${encodedPatterns}')) | ConvertFrom-Json`,
        `$path = '${inputPath.replace(/'/gu, "''")}'`,
        `Select-String -LiteralPath $path -Pattern $patterns -Encoding UTF8${condition.mode === "literal" ? " -SimpleMatch" : ""} -CaseSensitive | ForEach-Object { '{0}:' -f $_.LineNumber }`,
      ].join("; ");
      powershellScript = Buffer.from(script, "utf16le").toString("base64");
      args = ["-NoLogo", "-NoProfile", "-NonInteractive", "-OutputFormat", "Text", "-EncodedCommand", powershellScript];
    } else {
      args = kind === "rg"
        ? ["--no-config", "--color", "never", "--line-number", "--no-heading", "--encoding", "utf-8", ...(condition.mode === "literal" ? ["--fixed-strings"] : []), ...condition.patterns.flatMap((pattern) => ["--regexp", pattern]), "-"]
        : ["-n", ...(condition.mode === "literal" ? ["-F"] : ["-E"]), ...condition.patterns.flatMap((pattern) => ["-e", pattern]), "-"];
    }
    return await new Promise((resolve) => {
      let child;
      try { child = spawn(executable, args, { shell: false, stdio: ["pipe", "pipe", "pipe"] }); }
      catch { resolve({ kind: "unavailable" }); return; }
      const output: Buffer[] = [];
      let outputBytes = 0;
      let stderrBytes = 0;
      let settled = false;
      let timedOut = false;
      const finish = (value: Parameters<typeof resolve>[0]) => { if (settled) return; settled = true; clearTimeout(timer); resolve(value); };
      const timer = setTimeout(() => { timedOut = true; child.kill(); }, timeoutMs);
      child.stdout.on("data", (chunk: Buffer) => { outputBytes += chunk.length; if (outputBytes <= inputBytes + 1024 * 1024) output.push(chunk); });
      child.stderr.on("data", (chunk: Buffer) => { stderrBytes += chunk.length; });
      child.on("error", (error: NodeJS.ErrnoException) => finish(error.code === "ENOENT" ? { kind: "unavailable" } : { kind: "error", reason: `${kind}_error_${error.code ?? "unknown"}` }));
      child.on("close", (exitCode) => {
        if (timedOut) { finish({ kind: "timeout" }); return; }
        if (outputBytes > inputBytes + 1024 * 1024) { finish({ kind: "error", reason: "text_search_output_hard_limit" }); return; }
        const text = Buffer.concat(output).toString("utf8");
        const lines = text.split(/\r?\n/u).filter(Boolean).map((line) => line.slice(0, line.indexOf(":")));
        finish({ kind: "result", exitCode: exitCode ?? -1, lines, outputBytes: outputBytes + stderrBytes });
      });
      if (kind !== "powershell") {
        for (let index = 0; index < rows.length; index++) child.stdin.write(`${rows[index]!.text}\n`);
        child.stdin.end();
      }
    });
  } finally {
    if (temporaryDirectory) await rm(temporaryDirectory, { recursive: true, force: true });
  }
}

function supportsBackendCondition(kind: "rg" | "grep" | "powershell", condition: StoryQueryCondition): boolean {
  if (condition.mode === "literal" || kind === "rg") return true;
  return condition.patterns.every((pattern) => !/\\|\(\?/u.test(pattern));
}

export function storyTextBackendOrder(platform: NodeJS.Platform): Array<"rg" | "grep" | "powershell"> {
  return platform === "win32" ? ["powershell", "rg"] : ["grep", "rg"];
}

function uniqueRefs(rows: readonly StoryQueryTextRow[]) {
  const refs = new Map<string, StoryQueryTextRow["ref"]>();
  for (const row of rows) refs.set(canonicalSpecJson(row.ref), structuredClone(row.ref));
  return [...refs.values()];
}
function normalize(value: string): string { return value.normalize("NFC").replace(/[\t\r\n]+/gu, " "); }
function elapsed(started: number): number { return Math.max(0, Math.ceil(performance.now() - started)); }
function empty(status: StoryQueryTextResult["status"], engine: StoryQueryTextResult["costs"]["engine"], started: number, reason: string, inputBytes = 0, outputBytes = 0): StoryQueryTextResult {
  return { status, matchedRefs: [], costs: { inputBytes, outputBytes, elapsedMs: elapsed(started), engine }, reason };
}
