// Isomorphic (browser + Node) SDK for the Infinite Debate WebSocket API, with auto-reconnect.
import type {
  ClientMessage, DebateEvent, DebateState, EventOf, EventType, SamplingParams,
} from "./protocol.js";

export * from "./protocol.js";

type Handler<T extends EventType> = (ev: EventOf<T>) => void;
type AnyHandler = (ev: DebateEvent) => void;

interface WSLike {
  readyState: number;
  send(data: string): void;
  close(): void;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
}
type WSCtor = new (url: string) => WSLike;

async function resolveWebSocket(): Promise<WSCtor> {
  const g = globalThis as unknown as { WebSocket?: WSCtor };
  if (g.WebSocket) return g.WebSocket;
  const mod = await import("ws");
  return (mod.default ?? mod) as unknown as WSCtor;
}

export interface DebateClientOptions {
  url?: string;              // ws://host:8765/ws
  audio?: boolean;           // receive PCM16 audio frames
  think?: boolean;           // receive reasoning tokens
  reconnect?: boolean;
  maxBackoffMs?: number;
}

export class DebateClient {
  readonly url: string;
  state: DebateState = { session_id: null };
  private ws: WSLike | null = null;
  private handlers = new Map<string, Set<AnyHandler>>();
  private opts: Required<DebateClientOptions>;
  private backoff = 500;
  private closed = false;
  private outbox: ClientMessage[] = [];

  constructor(opts: DebateClientOptions = {}) {
    this.opts = {
      url: opts.url ?? "ws://localhost:8765/ws", audio: opts.audio ?? false, think: opts.think ?? false,
      reconnect: opts.reconnect ?? true, maxBackoffMs: opts.maxBackoffMs ?? 15000,
    };
    this.url = this.opts.url;
  }

  on<T extends EventType>(type: T, fn: Handler<T>): () => void;
  on(type: "*", fn: AnyHandler): () => void;
  on(type: string, fn: AnyHandler | Handler<EventType>): () => void {
    const set = this.handlers.get(type) ?? new Set<AnyHandler>();
    set.add(fn as AnyHandler);
    this.handlers.set(type, set);
    return () => set.delete(fn as AnyHandler);
  }

  private emit(ev: DebateEvent): void {
    if (ev.type === "hello") this.state = ev.state;
    if (ev.type === "session") {
      this.state = { ...this.state, session_id: ev.session_id, resolution: ev.resolution,
                     definitions: ev.definitions, debaters: ev.debaters, agenda: ev.agenda };
    }
    if (ev.type === "phase") this.state = { ...this.state, phase: ev.phase, question: ev.question };
    for (const key of [ev.type, "*"]) this.handlers.get(key)?.forEach((h) => h(ev));
  }

  async connect(): Promise<void> {
    const WS = await resolveWebSocket();
    await new Promise<void>((resolve) => {
      const ws = new WS(this.url);
      this.ws = ws;
      ws.onopen = () => {
        this.backoff = 500;
        this.raw({ type: "subscribe", audio: this.opts.audio, think: this.opts.think });
        for (const m of this.outbox.splice(0)) this.raw(m);
        resolve();
      };
      ws.onmessage = (m) => {
        try {
          const text = typeof m.data === "string" ? m.data : String(m.data);
          this.emit(JSON.parse(text) as DebateEvent);
        } catch { /* ignore malformed frame */ }
      };
      ws.onerror = () => { /* onclose handles retry */ };
      ws.onclose = () => {
        this.ws = null;
        if (this.closed || !this.opts.reconnect) return;
        this.emit({ type: "system", text: `disconnected — retrying in ${this.backoff} ms`, level: "warn", ts: Date.now() / 1000 });
        setTimeout(() => void this.connect(), this.backoff);
        this.backoff = Math.min(this.backoff * 2, this.opts.maxBackoffMs);
        resolve();
      };
    });
  }

  close(): void { this.closed = true; this.ws?.close(); }

  private raw(msg: ClientMessage): void {
    if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(msg));
    else this.outbox.push(msg);
  }

  // ---------------------------------------------------------------- typed command helpers
  command(text: string): void { this.raw({ type: "command", text }); }
  ask(debater: "A" | "B" | string, question: string): void { this.command(`/ask ${debater} ${question}`); }
  moderate(text: string): void { this.command(`/mod ${text}`); }
  pause(): void { this.command("/pause"); }
  play(): void { this.command("/play"); }
  stop(): void { this.command("/stop"); }
  next(): void { this.command("/next"); }
  judge(): void { this.command("/judge"); }
  swap(): void { this.command("/swap"); }
  setTTS(on: boolean): void { this.command(`/tts ${on ? "on" : "off"}`); }
  newTopic(topic: string): void { this.command(`/topic ${topic}`); }
  setParam(target: "A" | "B" | "both" | "curator" | "judge", key: keyof SamplingParams, value: number | boolean): void {
    this.command(`/set ${target} ${key} ${value}`);
  }
  setAudio(on: boolean): void { this.opts.audio = on; this.raw({ type: "subscribe", audio: on }); }
}

// ---------------------------------------------------------------- audio helpers
export function decodePcm16(b64: string): Int16Array {
  const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Int16Array(buf);
}

export function pcm16ToWav(pcm: Int16Array, sampleRate: number): Uint8Array {
  const dataBytes = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + dataBytes, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, dataBytes, true);
  new Int16Array(buf, 44).set(pcm);
  return new Uint8Array(buf);
}

/** Browser-only gapless player for streamed audio frames (Web Audio API). */
export class BrowserAudioPlayer {
  private ctx: AudioContext;
  private t = 0;
  constructor() { this.ctx = new AudioContext(); }
  enqueue(b64: string, sampleRate: number): void {
    const pcm = decodePcm16(b64);
    const buf = this.ctx.createBuffer(1, pcm.length, sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    this.t = Math.max(this.t, this.ctx.currentTime + 0.05);
    src.start(this.t);
    this.t += buf.duration;
  }
  async resume(): Promise<void> { await this.ctx.resume(); }
}
