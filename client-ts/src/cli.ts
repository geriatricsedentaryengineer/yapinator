#!/usr/bin/env node
// Terminal client: watch a live debate over WebSocket and control it with the same commands as the
// Python console (/ask, /mod, /set, /pause, /tts ...). Optionally archives received audio as WAV.
//   npx tsx src/cli.ts --url ws://gpu-box:8765/ws [--audio-dir ./audio] [--think]
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import * as readline from "node:readline";
import { DebateClient, decodePcm16, pcm16ToWav } from "./client.js";

const argv = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
};
const url = arg("url") ?? "ws://localhost:8765/ws";
const audioDir = arg("audio-dir");
const showThink = argv.includes("--think");

const C: Record<string, string> = { A: "\x1b[96m", B: "\x1b[93m", MOD: "\x1b[95m", USER: "\x1b[92m" };
const R = "\x1b[0m", D = "\x1b[2m", BOLD = "\x1b[1m";
const out = (s: string) => process.stdout.write(s);

const client = new DebateClient({ url, audio: Boolean(audioDir), think: showThink });

client.on("hello", (ev) => {
  out(`${BOLD}connected${R} ${D}${url}${R}\n`);
  if (ev.state.resolution) out(`${BOLD}RESOLUTION:${R} ${ev.state.resolution}\n`);
  for (const t of ev.transcript.slice(-6)) out(`${C[t.speaker] ?? ""}[T${t.turn_no}] ${t.name}:${R} ${t.text}\n`);
});
client.on("session", (ev) => {
  out(`\n${BOLD}${"=".repeat(70)}\nRESOLUTION:${R} ${ev.resolution}\n`);
  for (const k of ["A", "B"] as const) {
    const d = ev.debaters[k];
    out(`${C[k]}${BOLD}${d.name}${R} [${d.side}] — ${d.anchor}\n`);
  }
});
client.on("turn_start", (ev) => {
  const side = ev.side ? ` [${ev.side}]` : "";
  out(`\n${C[ev.speaker] ?? ""}${BOLD}[T${ev.turn_no}] ${ev.name}${side}${R} ${D}${ev.phase}${R}\n`);
});
client.on("think", (ev) => out(`${D}${ev.text}${R}`));
client.on("sentence", (ev) => {
  const bad = ev.flags.filter((f) => f !== "empirical_claim");
  out(`${C[ev.speaker] ?? ""}${ev.text}${R}${bad.length ? `${D} ⟨${bad.join(", ")}⟩${R}` : ""} `);
});
client.on("turn_end", (ev) => {
  out("\n");
  if (ev.meta.words) out(`${D}  ⏱ ${ev.meta.latency_first_sentence}s to first sentence · ${ev.meta.words} words${R}\n`);
});
client.on("turn_cancelled", (ev) => out(`\n${D}[T${ev.turn_no} interrupted]${R}\n`));
client.on("phase", (ev) => out(`\n${C.MOD}${D}── ${ev.phase} · ${ev.question}${R}\n`));
client.on("moderation", (ev) => out(`${D}  ⚑ moderator${ev.agent ? ` → ${ev.agent}` : ""}: ${ev.kind}${ev.example ? ` “${ev.example}”` : ""}${R}\n`));
client.on("factcheck", (ev) => out(`\x1b[33m  ✗ fact-check [T${ev.turn_no}]: “${ev.claim}” → ${ev.correction}${R}\n`));
client.on("summary", (ev) => out(`${D}  🧠 L${ev.level} T${ev.from_turn}–T${ev.to_turn}${R}\n`));
client.on("judge", (ev) => {
  const r = ev.result as Partial<import("./protocol.js").JudgeResult>;
  if (!r.A || !r.B) return;
  out(`\n${BOLD}⚖ JUDGE${R}\n`);
  for (const k of ["A", "B"] as const) {
    const s = r[k]!;
    const tot = s.responsiveness + s.reasoning + s.honesty + s.novelty + s.delivery;
    out(`  ${C[k]}${ev.names[k] ?? k}${R}: ${tot}/50 ${D}${s.comment}${R}\n`);
  }
  out(`  winner: ${ev.names[r.round_winner ?? ""] ?? r.round_winner} · unresolved: ${r.key_unresolved}\n`);
});
client.on("system", (ev) => out(`${ev.level ? "\x1b[33m" : D}» ${ev.text}${R}\n`));
if (audioDir) {
  mkdirSync(audioDir, { recursive: true });
  client.on("audio", (ev) => {
    const name = `T${String(ev.turn_no).padStart(5, "0")}_${String(ev.seq).padStart(7, "0")}_${ev.speaker}.wav`;
    writeFileSync(join(audioDir, name), pcm16ToWav(decodePcm16(ev.pcm16_b64), ev.sample_rate));
  });
}

const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  const t = line.trim();
  if (!t) return;
  if (t === "/quit-client") { client.close(); rl.close(); process.exit(0); }
  client.command(t);
});
process.on("SIGINT", () => { client.pause(); out(`${D}» sent /pause (type /play to resume, /quit-client to exit)${R}\n`); });

await client.connect();
