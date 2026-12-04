import { hashSpecBytes } from "./narrative-spec-hash.js";
import type { SpecIdentity, SpecSource, SpecSourceRef } from "./narrative-spec-types.js";

/** Implementations are trusted read-only providers and must not record usage or mutate storage. */
export interface ReasoningSpecSource {
  read(identity: SpecIdentity, ref: SpecSourceRef): Promise<SpecSource | undefined>;
}
export interface SpecReadAuthority {
  canRead(identity: SpecIdentity, ref: SpecSourceRef): boolean | Promise<boolean>;
}
export type ReadSpecSourcesResult =
  | { status: "ok"; sources: SpecSource[] }
  | { status: "unavailable" | "denied" | "stale" | "limit_exceeded" | "invalid_input"; refs: SpecSourceRef[] };

export async function readSpecSources(request: {
  identity: SpecIdentity; sources: readonly SpecSourceRef[]; access: SpecReadAuthority; provider: ReasoningSpecSource;
}): Promise<ReadSpecSourcesResult> {
  const digest = /^sha256:[0-9a-f]{64}$/u;
  if (!request || !request.identity || typeof request.identity.entityId !== "string" || !request.identity.entityId.trim() ||
      typeof request.identity.spaceId !== "string" || !request.identity.spaceId.trim() ||
      (request.identity.taskId !== undefined && (typeof request.identity.taskId !== "string" || !request.identity.taskId.trim())) ||
      !Array.isArray(request.sources) || !request.access || typeof request.access.canRead !== "function" ||
      !request.provider || typeof request.provider.read !== "function" ||
      request.sources.some((ref) => !ref || typeof ref.id !== "string" || !ref.id.trim() ||
        !Number.isSafeInteger(ref.revision) || ref.revision < 1 || typeof ref.hash !== "string" || !digest.test(ref.hash)))
    return { status: "invalid_input", refs: [] };
  // Check every permission first: denied requests must not disclose whether sources exist.
  const denied: SpecSourceRef[] = [];
  for (const ref of request.sources) if (!await request.access.canRead(request.identity, ref)) denied.push(ref);
  if (denied.length) return { status: "denied", refs: denied };
  const sources: SpecSource[] = [];
  for (const ref of request.sources) {
    const source = await request.provider.read(request.identity, ref);
    if (!source) return { status: "unavailable", refs: [ref] };
    if (typeof source.text !== "string" || typeof source.logicalId !== "string" || !source.logicalId.trim() ||
        !["protocol", "supplement", "example"].includes(source.kind) || !source.scope ||
        typeof source.scope.id !== "string" || !source.scope.id.trim() ||
        typeof source.scope.description !== "string" || !source.scope.description.trim() || !Number.isFinite(source.createdAt))
      return { status: "invalid_input", refs: [ref] };
    if (Buffer.byteLength(source.text, "utf8") > 64 * 1024) return { status: "limit_exceeded", refs: [ref] };
    let actualHash: string;
    try { actualHash = hashSpecBytes(source.text); } catch { return { status: "invalid_input", refs: [ref] }; }
    if (source.id !== ref.id || source.revision !== ref.revision || source.hash !== ref.hash || actualHash !== ref.hash)
      return { status: "stale", refs: [ref] };
    sources.push(structuredClone(source));
  }
  return { status: "ok", sources };
}
