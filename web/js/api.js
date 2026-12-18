// Thin fetch wrappers + the server-sent event stream.
async function req(method, url, body) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    if (body instanceof FormData) opt.body = body;
    else { opt.body = JSON.stringify(body); opt.headers["Content-Type"] = "application/json"; }
  }
  const r = await fetch(url, opt);
  if (!r.ok) {
    let msg = r.statusText, missing = null;
    try { const j = await r.json(); msg = j.detail || msg; missing = j.missing || null; } catch {}
    // a model / library / program that isn't there (mashlab/components.py): the page offers the fix (components.js)
    const mk = typeof msg === "string" ? msg.match(/\[component:([a-z0-9_]+)\]/) : null;
    if (mk) msg = msg.replace(mk[0], "").trim();
    if (missing) window.dispatchEvent(new CustomEvent("retex-missing", { detail: missing }));
    else if (mk) fetch("/api/components").then((x) => x.json()).then((c) => {
      const info = c.items.find((i) => i.key === mk[1]);
      if (info) window.dispatchEvent(new CustomEvent("retex-missing", { detail: info }));
    }).catch((e) => console.error(`couldn't look up how to fix "${mk[1]}" (the error itself is reported by the caller)`, e));
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.arrayBuffer();
}

export const api = {
  get: (u) => req("GET", u),
  post: (u, b) => req("POST", u, b ?? {}),
  put: (u, b) => req("PUT", u, b),
  patch: (u, b) => req("PATCH", u, b),
  del: (u) => req("DELETE", u),
};

// No quiet failures: something didn't work and Re-Tex carried on - show it on whichever Re-Tex page this is (the
// main window's toast, the tool windows' toast stack, or a plain box where neither exists), and log the error.
export function notice(msg, error) {
  console.error(msg, error ?? "");
  const host = document.getElementById("toastHost");
  if (host) {
    const el = document.createElement("div");
    el.className = "se-toast bad";
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => el.remove(), 9000);
    return;
  }
  const t = document.getElementById("toast");
  if (t) {
    t.textContent = msg;
    t.className = "err";
    t.hidden = false;
    clearTimeout(notice._t);
    notice._t = setTimeout(() => (t.hidden = true), 9000);
    return;
  }
  const el = document.createElement("div");
  el.style.cssText = "position:fixed;right:16px;bottom:16px;max-width:420px;padding:8px 14px;border-radius:12px;" +
    "background:#2b1f1f;color:#fff;border:1px solid #e2685f;z-index:99999;font-size:13px";
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 9000);
}
const noticed = new Set();
// the same problem again (a retry loop, every redraw): shown once per page, still logged every time
export function noticeOnce(key, msg, error) {
  if (noticed.has(key)) { console.error(msg, error ?? ""); return; }
  noticed.add(key);
  notice(msg, error);
}
// localStorage refused a write (settings won't be kept) or a saved setting couldn't be read (defaults used instead)
export function storageFailed(what, e, writing = true) {
  const why = e?.message || String(e);
  if (writing) noticeOnce("storage-write", `Your settings won't be kept: the browser refused to save them (${why}). ` +
    "Allow site data for this page (and not in a private window), or free up browser storage.", e);
  else noticeOnce("storage-read:" + what, `Your saved ${what} settings couldn't be read (${why}) - using the defaults this time.`, e);
}

export function connectEvents(onMsg) {
  let es;
  const open = () => {
    es = new EventSource("/api/events");
    es.onmessage = (e) => { try { onMsg(JSON.parse(e.data)); } catch (err) { console.error(err); } };
    es.onerror = () => { es.close(); setTimeout(open, 1500); onMsg({ type: "disconnected" }); };
  };
  open();
}

const peakCache = new Map();
export async function peaks(songId, stem) {
  const k = songId + "/" + stem;
  if (!peakCache.has(k)) {
    peakCache.set(k, api.get(`/api/songs/${songId}/peaks/${stem}`).then((b) => new Int8Array(b)).catch((e) => {
      noticeOnce("peaks:" + k, `Couldn't load the waveform of ${stem} (${e.message}) - it's drawn empty`, e);
      return null;
    }));
  }
  return peakCache.get(k);
}
export function dropPeaks(songId) {
  for (const k of [...peakCache.keys()]) if (k.startsWith(songId + "/")) peakCache.delete(k);
  for (const k of [...hiCache.keys()]) if (k.startsWith(songId + "/")) hiCache.delete(k);
}

// close-up waveform (16-bit min/max, a few thousand per second) - only fetched once you zoom in on a song
const hiCache = new Map();
export function peaksHi(songId, stem) {
  const k = songId + "/" + stem;
  if (!hiCache.has(k)) {
    hiCache.set(k, fetch(`/api/songs/${songId}/peaks_hi/${stem}`).then(async (r) => {
      if (!r.ok) {
        noticeOnce("peaksHi:" + k, `Couldn't load the close-up waveform of ${stem} (HTTP ${r.status} ${r.statusText}) - showing the coarse one`);
        return null;
      }
      return { pk: new Int16Array(await r.arrayBuffer()), pps: +r.headers.get("X-Peaks-Per-Sec") || 2205 };
    }).catch((e) => {
      noticeOnce("peaksHi:" + k, `Couldn't load the close-up waveform of ${stem} (${e.message}) - showing the coarse one`, e);
      return null;
    }));
  }
  return hiCache.get(k);
}
