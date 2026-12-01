import type { Plugin } from "@opencode-ai/plugin";
import {
  createOpencodeMemoryPlugin,
  loadConfig,
} from "../../src/index.ts";

const memModulePlugin: Plugin = async (input, options) => {
  const config = loadConfig({ cwd: input.directory });
  return createOpencodeMemoryPlugin({ config })(input, options);
};

export default {
  id: "mem-module",
  server: memModulePlugin,
};
