// Wire protocol of the Infinite Debate engine (mirrors debate/events.py publishers).

export type SpeakerKey = "A" | "B" | "MOD" | "USER";
export type Phase = "opening" | "clash" | "cross_exam" | "steelman" | "crystallize";

export interface SamplingParams {
  temperature: number; top_p: number; top_k: number; min_p: number;
  presence_penalty: number; repetition_penalty: number; max_tokens: number; think: boolean; seed: number;
}

export interface DebaterInfo {
  name: string; side: "PRO" | "CON"; anchor: string; voice: string;
  speed?: number; max_words?: number; sampling?: SamplingParams;
}

export interface DebateState {
  session_id: string | null; resolution?: string; definitions?: string[]; phase?: Phase; question?: string;
  round?: number; next_turn?: number; paused?: boolean; tts?: boolean;
  debaters?: Record<"A" | "B", DebaterInfo>; agenda?: string[];
  memory?: { records: number; curator: Record<string, number> };
}

export interface TranscriptTurn {
  turn_no: number; speaker: SpeakerKey; name: string; kind: string; text: string;
  phase: string; flags: string[]; ts: number;
}

interface Base { ts: number }

export type DebateEvent =
  | ({ type: "hello"; state: DebateState; transcript: TranscriptTurn[] } & Partial<Base>)
  | ({ type: "session"; session_id: string; topic: string; resolution: string; definitions: string[];
       resumed: boolean; debaters: Record<"A" | "B", DebaterInfo>; agenda: string[] } & Base)
  | ({ type: "turn_start"; turn_no: number; speaker: SpeakerKey; name: string; side: string;
       phase: string; question: string } & Base)
  | ({ type: "think"; turn_no: number; speaker: SpeakerKey; text: string } & Base)
  | ({ type: "sentence"; turn_no: number; speaker: SpeakerKey; text: string; flags: string[] } & Base)
  | ({ type: "turn_end"; turn_no: number; speaker: SpeakerKey; flags: string[];
       meta: { latency_first_sentence?: number; total_s?: number; words?: number;
               think_chars?: number; retried?: boolean; empty?: boolean } } & Base)
  | ({ type: "turn_cancelled"; turn_no: number | null; speaker: SpeakerKey } & Base)
  | ({ type: "speaking"; turn_no: number; speaker: SpeakerKey; text: string; duration: number } & Base)
  | ({ type: "audio"; turn_no: number; speaker: SpeakerKey; seq: number; sample_rate: number;
       pcm16_b64: string } & Base)
  | ({ type: "phase"; phase: Phase; question: string } & Base)
  | ({ type: "moderation"; kind: "repetition" | "parroting" | "drift" | "early_pivot" | "dropped_repeats"; agent?: string;
       turn_no: number; example?: string } & Base)
  | ({ type: "factcheck"; turn_no: number; speaker: "A" | "B"; claim: string; correction: string } & Base)
  | ({ type: "stance"; turn_no: number; speaker: "A" | "B"; stance: -1 | 0 | 1; evidence: string } & Base)
  | ({ type: "health"; turn_no: number; speaker: "A" | "B"; self_recycle: number; opp_recycle: number;
       self_sim: number; agree: number } & Base)
  | ({ type: "memory"; turn_no: number; added: number; stats: Record<string, number> } & Base)
  | ({ type: "summary"; level: number; from_turn: number; to_turn: number; text: string } & Base)
  | ({ type: "reflection"; agent: "A" | "B"; notes: string[] } & Base)
  | ({ type: "agenda"; added: number; pending: string[] } & Base)
  | ({ type: "judge"; names: Record<string, string>; result: JudgeResult | Record<string, never> } & Base)
  | ({ type: "system"; text: string; level?: "warn" | "error" } & Base);

export interface JudgeScores {
  responsiveness: number; reasoning: number; honesty: number; novelty: number; delivery: number; comment: string;
}
export interface JudgeResult {
  A: JudgeScores; B: JudgeScores; round_winner: "A" | "B" | "tie"; key_unresolved: string;
}

export type ClientMessage =
  | { type: "command"; text: string }
  | { type: "subscribe"; audio?: boolean; think?: boolean };

export type EventType = DebateEvent["type"];
export type EventOf<T extends EventType> = Extract<DebateEvent, { type: T }>;
