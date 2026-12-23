import { GPT, generate } from "./engine.js";

let model, run = 0;
// Let queued messages (stop, new song) in; setTimeout would add 4 ms or more each time.
const gate = new MessageChannel();
const pause = () => new Promise(r => { gate.port1.onmessage = r; gate.port2.postMessage(0); });

async function load() {
  const meta = await (await fetch("model/model.json")).json();
  const res = await fetch("model/weights.bin");
  if (!res.ok) throw new Error(`weights.bin: HTTP ${res.status}`);
  const buf = new Uint8Array(meta.bytes), reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, got);
    postMessage({ type: "progress", got: (got += value.length), total: meta.bytes });
  }
  if (got !== meta.bytes) throw new Error("weights.bin is incomplete");
  model = new GPT(meta, buf.buffer);
  postMessage({ type: "ready", meta });
}

onmessage = async ({ data }) => {
  const mine = ++run;                      // any new message cancels the current song
  if (data.type !== "generate") return;
  let n = 0;
  for (const token of generate(model, data.prompt, data.options)) {
    postMessage({ type: "token", run: data.run, token }, [token.attention.buffer]);
    if (++n % 3 === 0) await pause();
    if (mine !== run) return;
  }
  postMessage({ type: "done", run: data.run });
};

load().catch(e => postMessage({ type: "error", message: e.message }));
