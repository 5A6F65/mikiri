/**
 * Mikiri Web Worker entrypoint.
 *
 * Keeps all model weights, KV ring buffers, and compute off the browser main thread.
 * Supports:
 *   1. Full WASM SIMD128 mode (single C++17 module handles both MJAI encoding & inference)
 *   2. Hybrid WebGPU + WASM-encoder mode (WASM projects MJAI -> cells/masks; WebGPU runs the transformer)
 *   3. In-process handler (`MikiriWorkerController`) for direct unit testing without Worker globals.
 */

import { loadModelBytesWithCache } from "./opfs_cache.ts";
import { ReferenceMikiriBackend } from "./reference_backend.ts";
import { type MikiriManifest, parseMikiriPackage } from "./safetensors.ts";
import {
  type MikiriComputeBackend,
  type MikiriComputeRing,
  WebGpuMikiriBackend,
} from "./webgpu_backend.ts";
import type {
  InitOptions,
  MjaiEvent,
  ResolvedBackendKind,
  StepAnalysisResult,
  WorkerRequest,
  WorkerResponse,
} from "./worker_protocol.ts";

export interface WasmModuleLike {
  _malloc(bytes: number): number;
  _free(ptr: number): void;
  _mikiri_last_error(): number;
  _mikiri_model_load_bytes(ptr: number, len: number): number;
  _mikiri_model_destroy(model: number): void;
  _mikiri_session_create_v2(
    model: number, seat: number, eastOnly: number, botPtr: number, topK: number,
  ): number;
  _mikiri_session_destroy(session: number): void;
  _mikiri_session_reset_hand(session: number): void;
  _mikiri_session_feed_json(session: number, jsonPtr: number, withOutcome: number): number;
  _mikiri_session_probe_json(session: number, jsonPtr: number, withOutcome: number): number;
  _mikiri_session_apply_and_project(
    session: number, jsonPtr: number, cellsPtr: number, maskPtr: number, emitPtr: number, resetPtr: number,
  ): number;
  _mikiri_session_consume_pending_riichi_json(
    session: number, eventJsonPtr: number, framesConsumed: number,
  ): number;
  _mikiri_session_project_probe(
    session: number, jsonPtr: number, maxFrames: number,
    cellsPtr: number, masksPtr: number, outFramesPtr: number, outResetPtr: number,
  ): number;
  _mikiri_session_format_external_result_json(
    session: number, logitsPtr: number, probsPtr: number, maskPtr: number,
    framesConsumed: number, isLiveWrite: number, probeEventsJsonPtr: number,
    outcomeActPtr: number, outcomeTilePtr: number, valuePtr: number, temperaturePtr: number,
  ): number;
  UTF8ToString(ptr: number): string;
  stringToUTF8(str: string, outPtr: number, maxBytes: number): void;
  lengthBytesUTF8(str: string): number;
  HEAPU8: Uint8Array;
  HEAP16: Int16Array;
  HEAP32: Int32Array;
  HEAPF32: Float32Array;
}

export class MikiriWorkerController {
  private backendKind: ResolvedBackendKind | null = null;
  private manifest: MikiriManifest | null = null;
  private compute: MikiriComputeBackend | null = null;
  private ring: MikiriComputeRing | null = null;
  private wasm: WasmModuleLike | null = null;
  private wasmModelPtr = 0;
  private wasmSessionPtr = 0;
  private readonly post: (msg: WorkerResponse) => void;
  private queue: Promise<void> = Promise.resolve();

  constructor(post: (msg: WorkerResponse) => void) {
    this.post = post;
  }

  public handle(req: WorkerRequest): Promise<void> {
    const next = this.queue.then(() => this.handleSerial(req));
    this.queue = next.catch(() => {});
    return next;
  }

  private async handleSerial(req: WorkerRequest): Promise<void> {
    try {
      switch (req.kind) {
        case "init": {
          await this.handleInit(req.id, req.options);
          return;
        }
        case "feed": {
          const result = await this.handleFeed(req.events, Boolean(req.withOutcome));
          this.post({ id: req.id, ok: true, kind: "feed", result });
          return;
        }
        case "probe": {
          const result = await this.handleProbe(req.events, Boolean(req.withOutcome));
          this.post({ id: req.id, ok: true, kind: "probe", result });
          return;
        }
        case "analyze_log": {
          const results: StepAnalysisResult[] = [];
          const total = req.events.length;
          for (let i = 0; i < total; i++) {
            const res = await this.handleFeed(req.events[i], Boolean(req.withOutcome));
            results.push(res);
            if ((i & 7) === 7 || i + 1 === total) {
              this.post({ id: req.id, kind: "progress", stage: "analyze", completed: i + 1, total });
            }
          }
          this.post({ id: req.id, ok: true, kind: "analyze_log", results });
          return;
        }
        case "reset_hand": {
          this.ring?.reset();
          if (this.wasm && this.wasmSessionPtr) {
            this.wasm._mikiri_session_reset_hand(this.wasmSessionPtr);
          }
          this.post({ id: req.id, ok: true, kind: "ack" });
          return;
        }
        case "close": {
          this.dispose();
          this.post({ id: req.id, ok: true, kind: "ack" });
          return;
        }
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.post({ id: req.id, ok: false, error: message });
    }
  }

  private wasmLastError(): string {
    if (!this.wasm) return "mikiri: WASM module not loaded";
    const ptr = this.wasm._mikiri_last_error();
    return ptr ? this.wasm.UTF8ToString(ptr) : "mikiri: native WASM call failed";
  }

  private withCString<T>(s: string, fn: (ptr: number) => T): T {
    const wasm = this.wasm!;
    const len = wasm.lengthBytesUTF8(s) + 1;
    const ptr = wasm._malloc(len);
    if (!ptr) throw new Error("mikiri: WASM malloc failed");
    try {
      wasm.stringToUTF8(s, ptr, len);
      return fn(ptr);
    } finally {
      wasm._free(ptr);
    }
  }

  private async handleInit(reqId: number, options: InitOptions): Promise<void> {
    this.dispose();
    try {
      await this.initInternal(reqId, options);
    } catch (err) {
      this.dispose();
      throw err;
    }
  }

  private async initInternal(reqId: number, options: InitOptions): Promise<void> {
    if (!options.bot) throw new Error("mikiri: missing bot");
    const rawBytes = options.modelBytes ?? (
      options.modelUrl
        ? await loadModelBytesWithCache({
            url: options.modelUrl,
            cacheKey: options.cacheKey,
            expectedSha256: options.expectedSha256,
            onProgress: (loaded, total) =>
              this.post({ id: reqId, kind: "progress", stage: "download", completed: loaded, total }),
          })
        : null
    );
    if (!rawBytes) {
      throw new Error("mikiri: init requires either modelUrl or modelBytes");
    }

    const pkg = parseMikiriPackage(rawBytes);
    this.manifest = pkg.manifest;

    const pref = options.backend ?? "auto";

    // Load WASM module (used for MJAI encoding in WASM, WebGPU, and hybrid reference modes).
    if (options.wasmUrl) {
      const modFactory = (await import(options.wasmUrl)).default as () => Promise<WasmModuleLike>;
      const wasm = await modFactory();
      const bufPtr = wasm._malloc(rawBytes.byteLength);
      if (!bufPtr) throw new Error("mikiri: failed allocating WASM model buffer");
      try {
        wasm.HEAPU8.set(rawBytes, bufPtr);
        const modelPtr = wasm._mikiri_model_load_bytes(bufPtr, rawBytes.byteLength);
        if (!modelPtr) {
          const ePtr = wasm._mikiri_last_error();
          throw new Error(ePtr ? wasm.UTF8ToString(ePtr) : "mikiri: WASM model load failed");
        }
        this.wasm = wasm;
        this.wasmModelPtr = modelPtr;
      } finally {
        wasm._free(bufPtr);
      }

      this.wasmSessionPtr = this.withCString(options.bot, botPtr => wasm._mikiri_session_create_v2(
        this.wasmModelPtr, options.seat, options.eastOnly ? 1 : 0, botPtr, options.topK ?? 8,
      ));
      if (!this.wasmSessionPtr) throw new Error(this.wasmLastError());
    }

    if (pref === "reference") {
      this.compute = new ReferenceMikiriBackend(pkg);
      this.ring = this.compute.createRing();
      this.backendKind = "reference";
      this.post({ id: reqId, ok: true, kind: "init", backend: this.backendKind, manifest: pkg.manifest });
      return;
    }

    const wantWebGpu = pref === "webgpu" || (pref === "auto" && (await WebGpuMikiriBackend.isSupported()));
    if (wantWebGpu) {
      try {
        const wgslUrl = options.wgslUrl ?? new URL("../wgsl/mikiri_v1.wgsl", import.meta.url).href;
        const wgslResp = await fetch(wgslUrl);
        if (!wgslResp.ok) throw new Error(`mikiri: failed loading WGSL shader from '${wgslUrl}'`);
        const wgslSource = await wgslResp.text();
        this.compute = await WebGpuMikiriBackend.create(pkg, wgslSource);
        this.ring = this.compute.createRing();
        this.backendKind = "webgpu";
      } catch (err) {
        if (pref === "auto" && this.wasm && this.wasmSessionPtr) {
          this.ring?.destroy();
          this.ring = null;
          this.compute?.destroy();
          this.compute = null;
          this.backendKind = "wasm";
        } else {
          throw err;
        }
      }
    } else if (this.wasm && this.wasmSessionPtr) {
      this.backendKind = "wasm";
    } else {
      // Headless fallback when neither WebGPU nor WASM binary URL was provided.
      this.compute = new ReferenceMikiriBackend(pkg);
      this.ring = this.compute.createRing();
      this.backendKind = "reference";
    }

    this.post({ id: reqId, ok: true, kind: "init", backend: this.backendKind, manifest: pkg.manifest });
  }

  private formatExternalResult(
    logits: Float32Array,
    probabilities: Float32Array,
    legalMask: Uint8Array,
    framesConsumed: number,
    isLiveWrite: boolean,
    probeEventsJson: string | null,
    outcomeActionProbs: Float32Array | undefined,
    outcomeTileDanger: Float32Array | undefined,
    valueProbs: Float32Array | undefined,
    temperature: Float32Array | undefined,
  ): StepAnalysisResult {
    const wasm = this.wasm!;
    const logitsPtr = wasm._malloc(logits.byteLength);
    const probsPtr = wasm._malloc(probabilities.byteLength);
    const maskPtr = wasm._malloc(legalMask.byteLength);
    const oaPtr = outcomeActionProbs ? wasm._malloc(outcomeActionProbs.byteLength) : 0;
    const tdPtr = outcomeTileDanger ? wasm._malloc(outcomeTileDanger.byteLength) : 0;
    const valuePtr = valueProbs ? wasm._malloc(valueProbs.byteLength) : 0;
    const tempPtr = temperature ? wasm._malloc(temperature.byteLength) : 0;
    if ((valueProbs && !valuePtr) || (temperature && !tempPtr) ||
        !logitsPtr || !probsPtr || !maskPtr || (outcomeActionProbs && !oaPtr) || (outcomeTileDanger && !tdPtr)) {
      if (logitsPtr) wasm._free(logitsPtr);
      if (probsPtr) wasm._free(probsPtr);
      if (maskPtr) wasm._free(maskPtr);
      if (oaPtr) wasm._free(oaPtr);
      if (tdPtr) wasm._free(tdPtr);
      if (valuePtr) wasm._free(valuePtr);
      if (tempPtr) wasm._free(tempPtr);
      throw new Error("mikiri: WASM malloc failed in formatExternalResult");
    }
    try {
      wasm.HEAPF32.set(logits, logitsPtr >> 2);
      wasm.HEAPF32.set(probabilities, probsPtr >> 2);
      wasm.HEAPU8.set(legalMask, maskPtr);
      if (outcomeActionProbs && oaPtr) wasm.HEAPF32.set(outcomeActionProbs, oaPtr >> 2);
      if (valueProbs) wasm.HEAPF32.set(valueProbs, valuePtr >> 2);
      if (temperature) wasm.HEAPF32.set(temperature, tempPtr >> 2);
      if (outcomeTileDanger && tdPtr) wasm.HEAPF32.set(outcomeTileDanger, tdPtr >> 2);

      const invoke = (probePtr: number): StepAnalysisResult => {
        const outPtr = wasm._mikiri_session_format_external_result_json(
          this.wasmSessionPtr,
          logitsPtr,
          probsPtr,
          maskPtr,
          framesConsumed,
          isLiveWrite ? 1 : 0,
          probePtr,
          oaPtr,
          tdPtr,
          valuePtr,
          tempPtr,
        );
        if (!outPtr) throw new Error(this.wasmLastError());
        return JSON.parse(wasm.UTF8ToString(outPtr)) as StepAnalysisResult;
      };
      return probeEventsJson !== null
        ? this.withCString(probeEventsJson, (probePtr) => invoke(probePtr))
        : invoke(0);
    } finally {
      wasm._free(logitsPtr);
      wasm._free(probsPtr);
      wasm._free(maskPtr);
      if (oaPtr) wasm._free(oaPtr);
      if (tdPtr) wasm._free(tdPtr);
      if (valuePtr) wasm._free(valuePtr);
      if (tempPtr) wasm._free(tempPtr);
    }
  }

  private async handleFeed(events: MjaiEvent | MjaiEvent[], withOutcome: boolean): Promise<StepAnalysisResult> {
    if (!this.manifest || !this.backendKind) {
      throw new Error("mikiri: worker not initialized");
    }
    if (this.backendKind === "wasm" && this.wasm && this.wasmSessionPtr) {
      const jsonStr = JSON.stringify(events);
      return this.withCString(jsonStr, (ptr) => {
        const outPtr = this.wasm!._mikiri_session_feed_json(this.wasmSessionPtr, ptr, withOutcome ? 1 : 0);
        if (!outPtr) throw new Error(this.wasmLastError());
        return JSON.parse(this.wasm!.UTF8ToString(outPtr)) as StepAnalysisResult;
      });
    }
    if (!this.wasm || !this.wasmSessionPtr || !this.compute || !this.ring) {
      throw new Error("mikiri: MJAI feed requires WASM encoder session");
    }
    const evList = Array.isArray(events) ? events : [events];
    const a = this.manifest.actor;
    const cellElems = a.keys * a.slots;
    const cellsPtr = this.wasm._malloc(cellElems * 2);
    const maskPtr = this.wasm._malloc(a.actions);
    const emitPtr = this.wasm._malloc(4);
    const resetPtr = this.wasm._malloc(4);
    let lastMask: Uint8Array | null = null;
    let lastOut: Awaited<ReturnType<MikiriComputeBackend["advance"]>> | null = null;
    let consumed = 0;

    try {
      for (let ei = 0; ei < evList.length; ei++) {
        const ev = evList[ei];
        const isLastEv = ei + 1 === evList.length;
        const evStr = JSON.stringify(ev);

        // Atomic riichi bridge: if server echoed our own `reach`, reply immediately with the cached `dahai`.
        const pendingReply = this.withCString(evStr, (evPtr) => {
          const outPtr = this.wasm!._mikiri_session_consume_pending_riichi_json(
            this.wasmSessionPtr, evPtr, consumed,
          );
          if (!outPtr) throw new Error(this.wasmLastError());
          return this.wasm!.UTF8ToString(outPtr);
        });
        if (pendingReply.length > 0) {
          if (isLastEv) {
            return JSON.parse(pendingReply) as StepAnalysisResult;
          }
          continue;
        }

        const rc = this.withCString(evStr, (evPtr) =>
          this.wasm!._mikiri_session_apply_and_project(
            this.wasmSessionPtr, evPtr, cellsPtr, maskPtr, emitPtr, resetPtr,
          ),
        );
        if (rc !== 0) throw new Error(this.wasmLastError());
        if (this.wasm.HEAP32[resetPtr >> 2] !== 0) {
          this.ring.reset();
          lastOut = null;
          lastMask = null;
        }
        if (this.wasm.HEAP32[emitPtr >> 2] !== 0) {
          const cells = this.wasm.HEAP16.slice(cellsPtr >> 1, (cellsPtr >> 1) + cellElems);
          const mask = this.wasm.HEAPU8.slice(maskPtr, maskPtr + a.actions);
          lastOut = await this.compute.advance(this.ring, cells, mask, 1, withOutcome);
          lastMask = mask;
          consumed += 1;
        }
      }
    } finally {
      this.wasm._free(cellsPtr);
      this.wasm._free(maskPtr);
      this.wasm._free(emitPtr);
      this.wasm._free(resetPtr);
    }

    if (!lastOut || !lastMask) {
      return { acted: false, frames_consumed: consumed, chosen_action: -1, reply: null, top_k: [] };
    }
    return this.formatExternalResult(
      lastOut.logits,
      lastOut.probabilities,
      lastMask,
      consumed,
      true,
      null,
      lastOut.outcomeActionProbs,
      lastOut.outcomeTileDanger,
      lastOut.outcomeValueProbs,
      lastOut.outcomeTemperature,
    );
  }

  private async handleProbe(events: MjaiEvent | MjaiEvent[], withOutcome: boolean): Promise<StepAnalysisResult> {
    if (!this.manifest || !this.backendKind) {
      throw new Error("mikiri: worker not initialized");
    }
    if (!this.wasm || !this.wasmSessionPtr) {
      throw new Error("mikiri: probe requires initialized WASM session");
    }
    const jsonStr = JSON.stringify(events);
    if (this.backendKind === "wasm") {
      return this.withCString(jsonStr, (ptr) => {
        const outPtr = this.wasm!._mikiri_session_probe_json(this.wasmSessionPtr, ptr, withOutcome ? 1 : 0);
        if (!outPtr) throw new Error(this.wasmLastError());
        return JSON.parse(this.wasm!.UTF8ToString(outPtr)) as StepAnalysisResult;
      });
    }
    if (!this.compute || !this.ring) {
      throw new Error("mikiri: probe requires active compute backend and ring");
    }

    const evList = Array.isArray(events) ? events : [events];
    const maxFrames = Math.max(1, evList.length);
    const a = this.manifest.actor;
    const cellElems = a.keys * a.slots;
    const cellsPtr = this.wasm._malloc(maxFrames * cellElems * 2);
    const masksPtr = this.wasm._malloc(maxFrames * a.actions);
    const framesPtr = this.wasm._malloc(4);
    const resetPtr = this.wasm._malloc(4);

    let frames = 0;
    let branchCells: Int16Array;
    let branchMasks: Uint8Array;
    try {
      const rc = this.withCString(jsonStr, (ptr) =>
        this.wasm!._mikiri_session_project_probe(
          this.wasmSessionPtr, ptr, maxFrames, cellsPtr, masksPtr, framesPtr, resetPtr,
        ),
      );
      if (rc !== 0) throw new Error(this.wasmLastError());
      frames = this.wasm.HEAP32[framesPtr >> 2];
      if (frames === 0) {
        return { acted: false, frames_consumed: 0, chosen_action: -1, reply: null, top_k: [] };
      }
      branchCells = this.wasm.HEAP16.slice(cellsPtr >> 1, (cellsPtr >> 1) + frames * cellElems);
      branchMasks = this.wasm.HEAPU8.slice(masksPtr, masksPtr + frames * a.actions);
    } finally {
      this.wasm._free(cellsPtr);
      this.wasm._free(masksPtr);
      this.wasm._free(framesPtr);
      this.wasm._free(resetPtr);
    }

    const out = await this.compute.probe(this.ring, branchCells, branchMasks, frames, withOutcome);
    const lastIdx = frames - 1;
    const lastLogits = out.logits.subarray(lastIdx * a.actions, (lastIdx + 1) * a.actions);
    const lastProbs = out.probabilities.subarray(lastIdx * a.actions, (lastIdx + 1) * a.actions);
    const lastMask = branchMasks.subarray(lastIdx * a.actions, (lastIdx + 1) * a.actions);

    let lastOutcomeAct: Float32Array | undefined;
    let lastOutcomeTile: Float32Array | undefined;
    if (withOutcome && this.manifest.outcome && out.outcomeActionProbs && out.outcomeTileDanger) {
      const o = this.manifest.outcome;
      const oaStride = a.actions * o.ending_classes;
      const tdStride = this.manifest.riichi.physical_tiles * o.opponents * o.tile_danger_classes;
      lastOutcomeAct = out.outcomeActionProbs.subarray(lastIdx * oaStride, (lastIdx + 1) * oaStride);
      lastOutcomeTile = out.outcomeTileDanger.subarray(lastIdx * tdStride, (lastIdx + 1) * tdStride);
    }

    return this.formatExternalResult(
      lastLogits,
      lastProbs,
      lastMask,
      frames,
      false,
      jsonStr,
      lastOutcomeAct,
      lastOutcomeTile,
      out.outcomeValueProbs?.subarray(lastIdx * this.manifest.outcome!.value_bins),
      out.outcomeTemperature?.subarray(lastIdx),
    );
  }

  public dispose(): void {
    this.ring?.destroy();
    this.ring = null;
    this.compute?.destroy();
    this.compute = null;
    if (this.wasm) {
      if (this.wasmSessionPtr) this.wasm._mikiri_session_destroy(this.wasmSessionPtr);
      if (this.wasmModelPtr) this.wasm._mikiri_model_destroy(this.wasmModelPtr);
    }
    this.wasmSessionPtr = 0;
    this.wasmModelPtr = 0;
    this.wasm = null;
    this.backendKind = null;
    this.manifest = null;
  }
}

// Auto-wire when executed inside a browser Web Worker global scope.
const workerScope = globalThis as unknown as {
  postMessage?: (msg: WorkerResponse) => void;
  addEventListener?: (type: string, listener: (ev: { data: WorkerRequest }) => void) => void;
  document?: unknown;
};
if (typeof workerScope.postMessage === "function" && typeof workerScope.addEventListener === "function" && !workerScope.document) {
  const controller = new MikiriWorkerController((msg) => workerScope.postMessage!(msg));
  workerScope.addEventListener("message", (ev) => {
    void controller.handle(ev.data);
  });
}
