import assert from "node:assert/strict";

/** Fixtures name their answer paths/outcome explicitly; only copy the real pending identity. */
export function answerMap(origin: { target?: unknown }, legacyId: string, evidence: string,
  outcome: "resolved" | "cancelled" | "unclear", operationPaths: string[] = []) {
  const target = origin.target as { kind?: string; entries?: Array<{ entryId: string }> } | undefined;
  if (target?.kind === "operations") assert.equal(target.entries?.length, 1);
  return [{ entryId: target?.kind === "operations" ? target.entries![0]!.entryId : legacyId,
    outcome, operationPaths, evidenceQuotes: [evidence] }];
}

export function pendingTarget(origin: { target?: unknown }): any {
  const target = origin.target as { kind?: string; entries?: Array<{ target?: unknown }> } | undefined;
  if (target?.kind !== "operations") return target;
  assert.equal(target.entries?.length, 1);
  return target.entries![0]!.target;
}
