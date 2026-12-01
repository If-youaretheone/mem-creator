/** Input provenance is program metadata, never a model-supplied JSON field. */
const origins = new WeakMap<object, readonly string[]>();

export function probeResolutionOrigins(value: object): readonly string[] | undefined {
  return origins.get(value);
}
export function setProbeResolutionOrigins(value: object, paths: readonly string[]): void {
  origins.set(value, [...new Set(paths)]);
}
export function copyProbeResolutionOrigin(source: object, target: object): void {
  const paths = origins.get(source);
  if (paths !== undefined) setProbeResolutionOrigins(target, paths);
}
export function copyResolutionOrigins(source: unknown, target: readonly object[] | undefined): void {
  if (!Array.isArray(source) || target === undefined) return;
  target.forEach((entry, index) => {
    const original: unknown = source[index];
    if (typeof original === "object" && original !== null) copyProbeResolutionOrigin(original, entry);
  });
}
