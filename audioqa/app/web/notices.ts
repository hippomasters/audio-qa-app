import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

interface Entry {
  version: string;
  license?: string;
  dev?: boolean;
  optional?: boolean;
}

const root = import.meta.dirname;
const lock = JSON.parse(readFileSync(join(root, "package-lock.json"), "utf8")) as { packages: Record<string, Entry> };
const parts = ["Audio Q&A contains the software and the font below. Each has its own licence."];

for (const [path, entry] of Object.entries(lock.packages).sort(([a], [b]) => a.localeCompare(b))) {
  if (!path || entry.dev || entry.optional) continue;
  const name = path.slice(path.lastIndexOf("node_modules/") + "node_modules/".length);
  const files = readdirSync(join(root, path)).filter((file) => /^(licen[cs]e|notice|copying)/i.test(file)).sort();
  if (files.length === 0) throw new Error(`${name} has no licence file`);
  const texts = files.map((file) => readFileSync(join(root, path, file), "utf8").trim());
  parts.push(`${"=".repeat(78)}\n${name} ${entry.version} (${entry.license ?? "see below"})\n${"=".repeat(78)}\n\n${texts.join("\n\n")}`);
}

writeFileSync(join(root, "../static/THIRD_PARTY_NOTICES.txt"), `${parts.join("\n\n")}\n`);
