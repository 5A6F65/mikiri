/**
 * Public browser & Node SDK for Mikiri.
 */

import type { MikiriManifest } from "./safetensors.ts";
import type {
  InitOptions,
  MjaiEvent,
  ResolvedBackendKind,
  StepAnalysisResult,
  WorkerRequest,
  WorkerRequestPayload,
  WorkerResponse,
} from "./worker_protocol.ts";

export * from "./safetensors.ts";
export * from "./opfs_cache.ts";
export * from "./webgpu_backend.ts";
export * from "./reference_backend.ts";
export * from "./worker_protocol.ts";
export { MikiriWorkerController, type WasmModuleLike } from "./worker.ts";

export interface WorkerTransport {
  postMessage(msg: WorkerRequest): void;
  onMessage(handler: (msg: WorkerResponse) => void): void;
  onError?(handler: (err: Error) => void): void;
  terminate(): void;
}

export interface CreateClientOptions extends InitOptions {
  workerUrl?: string | URL;
  transport?: WorkerTransport;
  onDownloadProgress?: (loadedBytes: number, totalBytes: number | null) => void;
}

class BrowserWorkerTransport implements WorkerTransport {
  private readonly worker: Worker;

  constructor(workerUrl?: string | URL) {
    if (workerUrl !== undefined) {
      this.worker = new Worker(workerUrl, { type: "module" });
    } else if (import.meta.url.endsWith(".js") || import.meta.url.endsWith(".mjs")) {
      // Compiled JS distribution loads the sibling compiled worker.js directly in browsers.
      this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    } else {
      // Statically analyzable bundler worker entry (Vite / Webpack 5 / Rollup / Parcel).
      this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    }
  }

  public postMessage(msg: WorkerRequest): void {
    this.worker.postMessage(msg);
  }

  public onMessage(handler: (msg: WorkerResponse) => void): void {
    this.worker.addEventListener("message", (ev: MessageEvent<WorkerResponse>) => handler(ev.data));
  }

  public onError(handler: (err: Error) => void): void {
    this.worker.addEventListener("error", (ev: ErrorEvent) => {
      const detail = ev.message || "worker script failed to load or threw an uncaught error";
      handler(new Error(`mikiri: worker error: ${detail}`));
    });
    this.worker.addEventListener("messageerror", () => {
      handler(new Error("mikiri: worker message deserialization error"));
    });
  }

  public terminate(): void {
    this.worker.terminate();
  }
}

export class MikiriClient {
  public readonly backend: ResolvedBackendKind;
  public readonly manifest: MikiriManifest;

  private readonly transport: WorkerTransport;
  private nextId = 1;
  private readonly pending = new Map<
    number,
    {
      resolve: (resp: WorkerResponse) => void;
      reject: (err: Error) => void;
      onProgress?: (completed: number, total: number | null) => void;
    }
  >();

  private constructor(transport: WorkerTransport, backend: ResolvedBackendKind, manifest: MikiriManifest) {
    this.transport = transport;
    this.backend = backend;
    this.manifest = manifest;
  }

  public static async create(options: CreateClientOptions): Promise<MikiriClient> {
    const transport = options.transport ?? new BrowserWorkerTransport(options.workerUrl);
    const client = new MikiriClient(transport, "reference", null as unknown as MikiriManifest);
    transport.onMessage((msg) => client.dispatchResponse(msg));
    transport.onError?.((err) => client.rejectAllPending(err));

    let resp: WorkerResponse;
    try {
      resp = await client.send(
        {
          kind: "init",
          options: {
            modelUrl: options.modelUrl,
            modelBytes: options.modelBytes,
            wasmUrl: options.wasmUrl,
            wgslUrl: options.wgslUrl,
            expectedSha256: options.expectedSha256,
            cacheKey: options.cacheKey,
            seat: options.seat,
            eastOnly: options.eastOnly,
            bot: options.bot,
            topK: options.topK,
            backend: options.backend,
          },
        },
        options.onDownloadProgress,
      );
    } catch (err) {
      transport.terminate();
      throw err;
    }
    if (!("ok" in resp) || !resp.ok || resp.kind !== "init") {
      transport.terminate();
      throw new Error("mikiri: unexpected init response from worker");
    }
    (client as { backend: ResolvedBackendKind }).backend = resp.backend;
    (client as { manifest: MikiriManifest }).manifest = resp.manifest;
    return client;
  }

  private rejectAllPending(err: Error): void {
    const entries = Array.from(this.pending.values());
    this.pending.clear();
    for (const entry of entries) {
      entry.reject(err);
    }
  }

  private dispatchResponse(msg: WorkerResponse): void {
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    if ("kind" in msg && msg.kind === "progress") {
      entry.onProgress?.(msg.completed, msg.total);
      return;
    }
    this.pending.delete(msg.id);
    if (!msg.ok) {
      entry.reject(new Error(msg.error));
    } else {
      entry.resolve(msg);
    }
  }

  private send(
    payload: WorkerRequestPayload,
    onProgress?: (completed: number, total: number | null) => void,
  ): Promise<WorkerResponse> {
    const id = this.nextId++;
    return new Promise<WorkerResponse>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.transport.postMessage({ ...payload, id });
    });
  }

  public async feed(events: MjaiEvent | MjaiEvent[], options?: { withOutcome?: boolean }): Promise<StepAnalysisResult> {
    const resp = await this.send({ kind: "feed", events, withOutcome: options?.withOutcome });
    if ("ok" in resp && resp.ok && resp.kind === "feed") return resp.result;
    throw new Error("mikiri: unexpected feed response");
  }

  public async probe(events: MjaiEvent | MjaiEvent[], options?: { withOutcome?: boolean }): Promise<StepAnalysisResult> {
    const resp = await this.send({ kind: "probe", events, withOutcome: options?.withOutcome });
    if ("ok" in resp && resp.ok && resp.kind === "probe") return resp.result;
    throw new Error("mikiri: unexpected probe response");
  }

  public async analyzeLog(
    events: MjaiEvent[],
    options?: { withOutcome?: boolean; onProgress?: (completed: number, total: number | null) => void },
  ): Promise<StepAnalysisResult[]> {
    const resp = await this.send(
      { kind: "analyze_log", events, withOutcome: options?.withOutcome },
      options?.onProgress,
    );
    if ("ok" in resp && resp.ok && resp.kind === "analyze_log") return resp.results;
    throw new Error("mikiri: unexpected analyze_log response");
  }

  public async resetHand(): Promise<void> {
    await this.send({ kind: "reset_hand" });
  }

  public async close(): Promise<void> {
    try {
      await this.send({ kind: "close" });
    } finally {
      this.transport.terminate();
    }
  }
}

export const Riichi4P = {
  game: "riichi_4p" as const,
  encoding: "riichi-4p-2612" as const,
  create: async (options: CreateClientOptions): Promise<MikiriClient> => {
    const client = await MikiriClient.create(options);
    if (client.manifest.game !== "riichi_4p") {
      await client.close();
      throw new Error(`Riichi4P requires a riichi_4p package, got '${client.manifest.game}'`);
    }
    return client;
  },
};

export const Riichi3P = {
  game: "riichi_3p" as const,
  encoding: "riichi-3p-2612" as const,
  create: async (options: CreateClientOptions): Promise<MikiriClient> => {
    const client = await MikiriClient.create(options);
    if (client.manifest.game !== "riichi_3p") {
      await client.close();
      throw new Error(`Riichi3P requires a riichi_3p package, got '${client.manifest.game}'`);
    }
    return client;
  },
};
