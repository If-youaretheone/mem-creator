import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

interface EntityBindingRecord {
  version: 1;
  sessionId: string;
  entityId: string;
  selectedAt: number;
}

export class DshEntityBindingError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, { cause });
    this.name = "DshEntityBindingError";
  }
}

// Shared across plugin instances in this process. Disk remains authoritative;
// there is no cached entity to become stale after another instance selects one.
const operations = new Map<string, Promise<unknown>>();

/** Adapter state only: never writes memory documents or the DSH Session log. */
export class DshEntityBindings {
  readonly directory: string;

  constructor(memoryRoot: string, private readonly defaultEntityId: string, private readonly now = Date.now) {
    this.directory = path.resolve(memoryRoot, ".adapters", "dsh", "entity-bindings");
  }

  async resolve(sessionId: string, signal?: AbortSignal): Promise<string> {
    const target = this.filePath(sessionId);
    return this.enqueue(target, async () => {
      signal?.throwIfAborted();
      let text: string;
      try {
        text = await fs.readFile(target, "utf8");
      } catch (error) {
        signal?.throwIfAborted();
        // Only an absent binding permits the configured default. Corrupt,
        // inaccessible or incompatible state must not redirect memory traffic.
        if (isNodeError(error, "ENOENT")) return this.defaultEntityId;
        throw new DshEntityBindingError("Cannot read the DSH Session entity binding", error);
      }
      signal?.throwIfAborted();
      let record: unknown;
      try { record = JSON.parse(text); }
      catch (error) { throw new DshEntityBindingError("Invalid DSH Session entity binding JSON", error); }
      if (!isBinding(record, sessionId)) throw new DshEntityBindingError("Invalid DSH Session entity binding record");
      return record.entityId;
    });
  }

  async select(sessionId: string, entityId: string, signal?: AbortSignal): Promise<void> {
    const target = this.filePath(sessionId);
    if (entityId.trim().length === 0) throw new DshEntityBindingError("entityId must be non-empty");
    await this.enqueue(target, async () => {
      signal?.throwIfAborted();
      const record: EntityBindingRecord = { version: 1, sessionId, entityId, selectedAt: this.now() };
      if (!isBinding(record, sessionId)) throw new DshEntityBindingError("Invalid DSH Session entity binding record");
      const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
      try {
        await fs.mkdir(this.directory, { recursive: true });
        const handle = await fs.open(temporary, "wx", 0o600);
        try {
          await handle.writeFile(`${JSON.stringify(record)}\n`, "utf8");
          await handle.sync();
        } finally { await handle.close(); }
        signal?.throwIfAborted();
        // Publish only the complete file. A crash before rename leaves the
        // preceding selection intact; orphaned temporary files are never read.
        await fs.rename(temporary, target);
      } catch (error) {
        throw new DshEntityBindingError("Cannot save the DSH Session entity binding", error);
      } finally {
        await fs.unlink(temporary).catch(() => {});
      }
    });
  }

  private filePath(sessionId: string): string {
    if (sessionId.trim().length === 0) throw new DshEntityBindingError("sessionId must be non-empty");
    const digest = createHash("sha256").update(sessionId).digest("hex");
    return path.join(this.directory, `${digest}.json`);
  }

  private enqueue<T>(key: string, operation: () => Promise<T>): Promise<T> {
    const result = (operations.get(key) ?? Promise.resolve()).then(operation);
    const settled = result.then(() => {}, () => {});
    operations.set(key, settled);
    void settled.then(() => { if (operations.get(key) === settled) operations.delete(key); });
    return result;
  }
}

function isBinding(value: unknown, sessionId: string): value is EntityBindingRecord {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  return record.version === 1 && record.sessionId === sessionId &&
    typeof record.entityId === "string" && record.entityId.trim().length > 0 &&
    typeof record.selectedAt === "number" && Number.isFinite(record.selectedAt);
}

function isNodeError(error: unknown, code: string): boolean {
  return error instanceof Error && "code" in error && error.code === code;
}
