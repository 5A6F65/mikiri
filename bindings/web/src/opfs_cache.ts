/**
 * Browser Origin Private File System (OPFS) weight cache with SHA-256 verification.
 *
 * Model packages are
 * downloaded once and served directly from local OPFS storage on subsequent loads,
 * with graceful fallback when OPFS is unavailable (e.g. incognito or Node).
 */

export interface WeightLoadOptions {
  url: string;
  cacheKey?: string;
  expectedSha256?: string;
  onProgress?: (loadedBytes: number, totalBytes: number | null) => void;
  signal?: AbortSignal;
}

export async function sha256Hex(data: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", data as BufferSource);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function sanitizeKey(key: string): string {
  return key.replace(/[^a-zA-Z0-9._-]/g, "_");
}

async function getOpfsRoot(): Promise<FileSystemDirectoryHandle | null> {
  try {
    const storage = globalThis.navigator?.storage;
    if (!storage || typeof storage.getDirectory !== "function") {
      return null;
    }
    const root = await storage.getDirectory();
    return await root.getDirectoryHandle("mikiri-weights", { create: true });
  } catch {
    return null;
  }
}

async function readOpfsFile(dir: FileSystemDirectoryHandle, fileName: string): Promise<Uint8Array | null> {
  try {
    const handle = await dir.getFileHandle(fileName);
    const file = await handle.getFile();
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

async function writeOpfsFile(dir: FileSystemDirectoryHandle, fileName: string, data: Uint8Array): Promise<void> {
  try {
    const handle = await dir.getFileHandle(fileName, { create: true });
    const writable = await handle.createWritable();
    await writable.write(data as BufferSource);
    await writable.close();
  } catch {
    // Ignore cache write errors (quota / private mode) — download already succeeded.
  }
}

async function fetchWithProgress(
  url: string,
  onProgress?: (loaded: number, total: number | null) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    throw new Error(`mikiri: failed fetching model '${url}' (HTTP ${resp.status})`);
  }
  const contentLenHeader = resp.headers.get("content-length");
  const total = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : null;
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, Number.isFinite(total) ? total : null);
    }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

export async function defaultCacheKey(url: string): Promise<string> {
  const pathPart = url.split(/[?#]/, 1)[0] ?? "";
  const baseName = pathPart.split("/").filter(Boolean).pop() ?? "model.mikiri";
  const urlHash = await sha256Hex(new TextEncoder().encode(url));
  return sanitizeKey(`${baseName}_${urlHash.slice(0, 16)}`);
}

export async function loadModelBytesWithCache(options: WeightLoadOptions): Promise<Uint8Array> {
  const cacheName = options.cacheKey ? sanitizeKey(options.cacheKey) : await defaultCacheKey(options.url);
  const expected = options.expectedSha256?.toLowerCase();
  const dir = await getOpfsRoot();

  if (dir) {
    const cached = await readOpfsFile(dir, cacheName);
    if (cached && cached.byteLength > 8) {
      if (!expected || (await sha256Hex(cached)) === expected) {
        options.onProgress?.(cached.byteLength, cached.byteLength);
        return cached;
      }
    }
  }

  const downloaded = await fetchWithProgress(options.url, options.onProgress, options.signal);
  if (expected) {
    const actual = await sha256Hex(downloaded);
    if (actual !== expected) {
      throw new Error(`mikiri: SHA-256 mismatch for '${options.url}': expected ${expected}, got ${actual}`);
    }
  }
  if (dir) {
    await writeOpfsFile(dir, cacheName, downloaded);
  }
  return downloaded;
}
