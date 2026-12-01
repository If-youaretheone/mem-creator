import { createLLMClient, loadConfig } from "../ConfigLoader.js";

const configPath = readConfigPath(process.argv.slice(2));
try {
  const config = loadConfig(configPath === undefined ? {} : { configPath });
  const result = await createLLMClient(config).checkConnection();
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (result.status !== "ok") process.exitCode = 1;
} catch (error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  process.stderr.write(`${JSON.stringify({ status: "configuration_error", detail: message })}\n`);
  process.exitCode = 1;
}

function readConfigPath(args: readonly string[]): string | undefined {
  if (args.length === 0) return undefined;
  if (args.length === 2 && args[0] === "--config" && args[1] !== undefined) return args[1];
  throw new Error("usage: npm run llm:check -- [--config path]");
}
