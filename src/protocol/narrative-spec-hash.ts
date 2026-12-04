import { createHash } from "node:crypto";
import type { SpecDigest } from "./narrative-spec-types.js";

/** Deterministic JSON with no lossy JavaScript values or non-plain objects. */
export function canonicalSpecJson(value: unknown): string {
  const seen = new Set<object>();
  const encode = (input: unknown): string => {
    if (input === null || typeof input === "boolean") return JSON.stringify(input);
    if (typeof input === "string") {
      assertWellFormed(input);
      return JSON.stringify(input);
    }
    if (typeof input === "number" && Number.isFinite(input)) return JSON.stringify(input);
    if (typeof input !== "object") throw new TypeError("Value is not lossless JSON");
    if (seen.has(input)) throw new TypeError("Cyclic value is not JSON");
    seen.add(input);
    try {
      if (Array.isArray(input)) {
        if (Reflect.ownKeys(input).some((key) => typeof key !== "string" || (key !== "length" && (!/^(0|[1-9][0-9]*)$/u.test(key) || Number(key) >= input.length)))) throw new TypeError("Array properties are not lossless JSON");
        const entries: string[] = [];
        for (let i = 0; i < input.length; i++) {
          const descriptor = Object.getOwnPropertyDescriptor(input, i);
          if (!descriptor || !descriptor.enumerable || !('value' in descriptor)) throw new TypeError("Array entries must be enumerable data properties");
          entries.push(encode(descriptor.value));
        }
        return `[${entries.join(",")}]`;
      }
      if (Object.getPrototypeOf(input) !== Object.prototype && Object.getPrototypeOf(input) !== null)
        throw new TypeError("Only plain JSON objects are supported");
      if (Object.getOwnPropertySymbols(input).length) throw new TypeError("Symbol keys are not JSON");
      if (Object.getOwnPropertyNames(input).length !== Object.keys(input).length) throw new TypeError("Non-enumerable properties are not lossless JSON");
      const record = input as Record<string, unknown>;
      return `{${Object.keys(record).sort().map((key) => {
        assertWellFormed(key);
        const descriptor = Object.getOwnPropertyDescriptor(record, key);
        if (!descriptor || !('value' in descriptor)) throw new TypeError("Accessors are not JSON");
        return `${JSON.stringify(key)}:${encode(descriptor.value)}`;
      }).join(",")}}`;
    } finally { seen.delete(input); }
  };
  return encode(value);
}

export function assertWellFormed(value: string): void {
  // UTF-8 encoding would otherwise silently replace isolated surrogates.
  if (Buffer.from(value, "utf8").toString("utf8") !== value) throw new TypeError("Malformed Unicode string");
}
export function hashSpecBytes(value: string | Uint8Array): SpecDigest {
  if (typeof value === "string") assertWellFormed(value);
  return `sha256:${createHash("sha256").update(value).digest("hex")}`;
}
export function hashSpecJson(value: unknown): SpecDigest { return hashSpecBytes(canonicalSpecJson(value)); }
