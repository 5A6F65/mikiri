/**
 * Typed RPC protocol between main thread and the Mikiri Web Worker.
 */

import type { MikiriManifest } from "./safetensors.ts";

export type BackendPreference = "auto" | "webgpu" | "wasm" | "reference";
export type ResolvedBackendKind = "webgpu" | "wasm" | "reference";

export interface MjaiEvent {
  type: string;
  [key: string]: unknown;
}

export interface ActionCandidate {
  action_id: number;
  prob: number;
  logit: number;
  label: string;
  mjai: MjaiEvent | null;
  outcome?: number[];
}

export interface TileDangerOutput {
  physical_tiles: number;
  opponents: number;
  classes: number;
  probs: number[];
}

export type StepAnalysisResult = {
  acted: boolean;
  frames_consumed: number;
  chosen_action: number;
  reply: MjaiEvent | null;
  top_k: ActionCandidate[];
} & (
  | { tile_danger: TileDangerOutput; value_probs: number[]; temperature: number }
  | { tile_danger?: never; value_probs?: never; temperature?: never }
);

export interface InitOptions {
  bot: string;
  modelUrl?: string;
  modelBytes?: Uint8Array;
  wasmUrl?: string;
  wgslUrl?: string;
  expectedSha256?: string;
  cacheKey?: string;
  seat: number;
  eastOnly?: boolean;
  topK?: number;
  backend?: BackendPreference;
}

export type WorkerRequestPayload =
  | { kind: "init"; options: InitOptions }
  | { kind: "feed"; events: MjaiEvent | MjaiEvent[]; withOutcome?: boolean }
  | { kind: "probe"; events: MjaiEvent | MjaiEvent[]; withOutcome?: boolean }
  | { kind: "analyze_log"; events: MjaiEvent[]; withOutcome?: boolean }
  | { kind: "reset_hand" }
  | { kind: "close" };

export type WorkerRequest = WorkerRequestPayload & { id: number };

export type WorkerResponse =
  | { id: number; ok: true; kind: "init"; backend: ResolvedBackendKind; manifest: MikiriManifest }
  | { id: number; ok: true; kind: "feed"; result: StepAnalysisResult }
  | { id: number; ok: true; kind: "probe"; result: StepAnalysisResult }
  | { id: number; ok: true; kind: "analyze_log"; results: StepAnalysisResult[] }
  | { id: number; ok: true; kind: "ack" }
  | { id: number; ok: false; error: string }
  | { id: number; kind: "progress"; stage: "download" | "analyze"; completed: number; total: number | null };
