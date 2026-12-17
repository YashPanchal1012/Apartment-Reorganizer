// Convert a 3DGS .ply to .spz with Spark's own encoder, so the viewer reads exactly what it wrote.
// Usage: node tools/ply_to_spz.mjs in.ply out.spz [maxSh]
import { readFileSync, writeFileSync } from "node:fs";
import { transcodeSpz } from "@sparkjsdev/spark";

const [input, output, maxSh = "1"] = process.argv.slice(2);
if (!input || !output) {
  console.error("Usage: node tools/ply_to_spz.mjs in.ply out.spz [maxSh]");
  process.exit(2);
}
const { fileBytes } = await transcodeSpz({
  inputs: [{ fileBytes: new Uint8Array(readFileSync(input)), pathOrUrl: input }],
  maxSh: Number(maxSh),
});
writeFileSync(output, fileBytes);
