// Run by test_web_export.py: loads an exported model and prints what the JS engine computes.
import { readFileSync } from "node:fs";
import { GPT, Tokenizer, generate } from "../web/engine.js";

const { dir, ids, texts, tags } = JSON.parse(readFileSync(0, "utf8"));
const meta = JSON.parse(readFileSync(`${dir}/model.json`, "utf8"));
const raw = readFileSync(`${dir}/weights.bin`);
const weights = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length);
const model = new GPT(meta, weights);
const plain = new GPT(meta, weights, { wasm: false });
const tok = new Tokenizer(meta);

const logits = ids.map(id => Array.from(model.step(id)));
const opts = { temperature: 0.8, topK: 5, suppress: meta.unk_id, seed: 1, maxTokens: 3 * model.context_size };
const out = [...generate(model, ids.slice(0, 2), opts)];
console.log(JSON.stringify({
  simd: model.kernel !== null && plain.kernel === null,
  logits,
  plainLogits: ids.map(id => Array.from(plain.step(id))),
  generated: out.map(t => t.id),
  attentionSums: out.map(t => Array.from(t.attention).reduce((a, b) => a + b, 0) / 255 / (model.n_layer * model.n_head)),
  encoded: texts.map(t => tok.encode(tok.preprocess(t))),
  prompts: [tok.prompt("", "x"), tok.prompt("Ab", ""), tok.prompt("Ab", "ba")],
  classes: tags.map(t => tok.classify(t)),
}));
