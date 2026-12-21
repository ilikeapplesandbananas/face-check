"use client";

import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";

const paths = {
  scan: (
    <>
      <path d="M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m13-5v4a1 1 0 0 1-1 1h-4" />
      <path d="M9 10h.01M15 10h.01M9 15c1.8 1.5 4.2 1.5 6 0" />
    </>
  ),
  search: (
    <>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="m16 16 4 4" />
    </>
  ),
  layers: <path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5" />,
  settings: (
    <>
      <circle cx="12" cy="12" r="3" />
      <path
        d="m10 3-.6 2.3-2 .9-2.1-1.1-2.1 2.1 1.1 2.1-.9 2L1 12l2.4.7.9 2-1.1 2.1 2.1 2.1 2.1-1.1 2 .9.6 2.3h3l.7-2.3 2-.9 2.1 1.1 2.1-2.1-1.1-2.1.9-2 2.3-.7v-2l-2.3-.7-.9-2 1.1-2.1-2.1-2.1-2.1 1.1-2-.9L13 3z"
        transform="translate(.5 .5) scale(.96)"
      />
    </>
  ),
  upload: <path d="M12 16V4m-4 4 4-4 4 4M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4" />,
  globe: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3a15 15 0 0 1 0 18 15 15 0 0 1 0-18Z" />
    </>
  ),
  arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
  external: <path d="M6 18 18 6m-9 0h9v9" />,
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5m0-8h.01" />
    </>
  ),
  close: <path d="m6 6 12 12M6 18 18 6" />,
  image: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <circle cx="9" cy="9" r="1.5" />
      <path d="m3 17 5-4 4 3 4-6 5 6" />
    </>
  ),
};

function Icon({ name, className = "size-[18px]" }: { name: keyof typeof paths; className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name]}
    </svg>
  );
}

const samples = [
  ["Sarah", "1534528741775-53994a69daeb"],
  ["David", "1507003211169-0a1dd7228f2d"],
  ["Elena", "1494790108377-be9c29b29330"],
  ["Marcus", "1500648767791-00dcc994a43e"],
  ["Sophia", "1517841905240-472988babdf9"],
  ["Lucas", "1539571696357-5a69c17a67c6"],
].map(([name, id]) => ({
  name,
  src: `https://images.unsplash.com/photo-${id}?auto=format&fit=crop&w=480&q=85`,
}));

const ENGINE_LABELS: Record<string, string> = {
  local: "Local index",
  yandex: "Yandex CBIR",
  google_lens: "Google Lens",
  facecheck: "FaceCheck",
  web: "Web search",
};

const shell = "mx-auto w-full max-w-[1232px] px-5 sm:px-8 lg:px-12";
const card = "rounded-[14px] border border-line bg-white";
const subtleButton =
  "inline-flex min-h-11 cursor-pointer items-center justify-center gap-2 rounded-lg border border-line bg-white px-3.5 text-sm font-semibold hover:bg-paper disabled:cursor-not-allowed";
const primaryButton =
  "flex min-h-12 w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-base font-semibold text-white hover:bg-accent-hover disabled:cursor-not-allowed disabled:bg-accent-tint disabled:text-accent-hover";
const field = "mt-2 min-h-11 w-full rounded-lg border border-line bg-white px-3 text-base text-ink placeholder:text-muted";
const initialEndpoint = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/+$/, "");

type Health = {
  indexed_faces_count?: number;
  has_serpapi_configured?: boolean;
  has_facecheck_configured?: boolean;
};

type Match = {
  indexed_face_id: string | number;
  source_image_url: string;
  page_context_url: string;
  confidence_percent: number;
  raw_cosine_similarity: number;
  match_tier?: string;
  biometrically_verified?: boolean;
  source_engine?: string;
};

type SearchResult = { search_id: string | number; matches: Match[] };

function httpUrl(value: string) {
  try {
    const url = new URL(value);
    return /^(https?):$/.test(url.protocol) && !url.username && !url.password ? url.href : undefined;
  } catch {
    return undefined;
  }
}

async function request<T>(endpoint: string, route: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${endpoint}${route}`, {
      signal: AbortSignal.timeout(route === "/health" ? 4000 : 60000),
      ...options,
    });
  } catch {
    throw new Error("Could not reach the search service. Check the service URL in Settings and make sure it's running.");
  }
  const data = (await response.json().catch(() => null)) as { detail?: unknown } | null;
  if (!response.ok || !data) {
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `The service could not complete the request (${response.status}).`,
    );
  }
  return data as T;
}

function Photo({ src, alt, className = "" }: { src?: string; alt: string; className?: string }) {
  const [failed, setFailed] = useState<string>();
  return src && failed !== src ? (
    <img
      src={src}
      alt={alt}
      referrerPolicy="no-referrer"
      onError={() => setFailed(src)}
      className={`h-full w-full object-cover ${className}`}
    />
  ) : (
    <span
      className="grid h-full w-full place-items-center bg-accent-tint px-3 text-center text-xs text-muted"
      role="img"
      aria-label={`${alt} unavailable`}
    >
      <span className="flex flex-col items-center gap-1.5">
        <Icon name="image" />
        <span>Preview blocked</span>
      </span>
    </span>
  );
}

function FaceDiagram() {
  return (
    <svg viewBox="0 0 300 181" className="mx-auto h-[174px] w-full max-w-[300px]" aria-hidden="true" fill="none">
      <defs>
        <pattern id="face-grid" width="15" height="15" patternUnits="userSpaceOnUse">
          <path d="M15 0H0v15" stroke="var(--color-guide-mark)" strokeOpacity=".16" strokeWidth=".7" />
        </pattern>
      </defs>
      <rect x="30" y="8" width="240" height="158" fill="url(#face-grid)" />
      <path d="M30 30V8h22m196 0h22v22M30 144v22h22m196 0h22v-22" stroke="var(--color-guide-mark)" strokeWidth="1" />
      <path d="M150 9v157M31 88h238" stroke="var(--color-guide-mark)" strokeOpacity=".4" strokeDasharray="3 4" />
      <ellipse cx="150" cy="87" rx="66" ry="67" stroke="var(--color-guide-mark)" strokeOpacity=".55" strokeDasharray="2 4" />
      <path
        d="M105 77c-7-4-10 4-6 16l8 11m88-27c7-4 10 4 6 16l-8 11M106 88c-3-12-3-36 11-49 9-8 20-12 33-12s24 4 33 12c14 13 14 37 11 49-2 28-14 48-33 57-8 4-14 4-22 0-19-9-31-29-33-57Z"
        stroke="var(--color-guide-copy)"
        strokeWidth="1.15"
      />
      <path
        d="M105 73c10-25 35-29 54-33 14 4 25 16 35 33M115 74c7-5 15-5 24-1m22 0c9-4 17-4 24 1M118 85q10-8 20 0-10 7-20 0Zm44 0q10-8 20 0-10 7-20 0Zm-14 1-5 18 7 4 7-4m-22 17q15-9 30 0-15 10-30 0Z"
        stroke="var(--color-guide-mark)"
        strokeWidth="1.05"
      />
      <path
        d="m128 85 22 22 22-22m-22 22-14 14h28l-14-14m-22-22h44m-44 0-11-24m55 24 11-24"
        stroke="var(--color-guide-mark)"
        strokeOpacity=".7"
        strokeDasharray="3 3"
      />
      {[
        [128, 85],
        [172, 85],
        [150, 107],
        [136, 121],
        [164, 121],
      ].map(([x, y]) => (
        <circle
          key={`${x},${y}`}
          cx={x}
          cy={y}
          r="2.6"
          fill="var(--color-amber)"
          stroke="var(--color-guide)"
          strokeWidth="1"
        />
      ))}
      <path d="M128 84 91 58H55m109 63 47 12h32" stroke="var(--color-guide-mark)" strokeOpacity=".8" />
      <circle cx="55" cy="58" r="2" fill="var(--color-amber)" />
      <circle cx="243" cy="133" r="2" fill="var(--color-amber)" />
    </svg>
  );
}

function Settings({
  endpoint,
  apiKey,
  onSave,
  onClose,
}: {
  endpoint: string;
  apiKey: string;
  onSave: (url: string, key: string) => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [url, setUrl] = useState(endpoint);
  const [key, setKey] = useState(apiKey);
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  return (
    <dialog
      ref={dialog}
      onCancel={onClose}
      aria-labelledby="settings-title"
      className="m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-[488px] overflow-auto rounded-[14px] border border-line bg-white p-6 text-ink backdrop:bg-guide/55 sm:p-7"
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          const safe = httpUrl(url.trim());
          if (!safe) {
            setInvalid(true);
            return;
          }
          onSave(safe.replace(/\/+$/, ""), key.trim());
        }}
      >
        <div className="flex items-center justify-between gap-3">
          <h2 id="settings-title" className="text-2xl font-semibold tracking-tight">
            Search settings
          </h2>
          <button type="button" aria-label="Close settings" className={`${subtleButton} size-11 px-0`} onClick={onClose}>
            <Icon name="close" />
          </button>
        </div>
        <p className="mt-2 text-sm leading-6 text-muted">
          Connect to your VeriFace backend. Entered settings are kept in memory only until you reload this page.
        </p>
        <label className="mt-5 block text-sm font-semibold">
          Service URL
          <input
            autoFocus
            type="url"
            required
            value={url}
            onChange={(event) => {
              setUrl(event.target.value);
              setInvalid(false);
            }}
            className={field}
          />
        </label>
        {invalid && (
          <p className="mt-2 text-sm text-notice-ink" role="alert">
            Enter a valid HTTP or HTTPS service URL.
          </p>
        )}
        <label className="mt-4 block text-sm font-semibold">
          SerpApi key <span className="font-normal text-muted">(optional override)</span>
          <input
            type="password"
            value={key}
            autoComplete="off"
            placeholder="Configured in backend/.env if left blank"
            onChange={(event) => setKey(event.target.value)}
            className={field}
          />
        </label>
        <p className="mt-2 text-sm leading-6 text-muted">
          Enables Yandex CBIR and Google Lens reverse search. For best security, configure{" "}
          <code className="font-mono text-xs">VERIFACE_SERPAPI_API_KEY</code> in <code className="font-mono text-xs">backend/.env</code>.
          When web search is on, a cropped face image is temporarily sent to external image hosts so Yandex can look for public matches.
        </p>
        <button type="submit" className={`${primaryButton} mt-6`}>
          Save settings
        </button>
      </form>
    </dialog>
  );
}

function Results({
  results,
  votes,
  onVote,
}: {
  results: SearchResult;
  votes: Record<string, string>;
  onVote: (match: Match, yes: boolean) => void;
}) {
  return (
    <section aria-labelledby="results-heading" className="mt-10 border-t border-line pt-6">
      <h2 id="results-heading" className="text-2xl font-semibold tracking-tight" aria-live="polite">
        {results.matches.length} {results.matches.length === 1 ? "possible match" : "possible matches"}
      </h2>
      <p className="mt-1 text-sm text-muted">
        Similarity scores are calibrated from ArcFace 512D cosine distance and are not proof of identity. Always verify the original source.
      </p>
      {results.matches.length === 0 && (
        <p className={`${card} mt-4 p-5 text-sm text-muted`}>
          No faces reached the matching threshold. Try a clear, front-facing photo or check your index.
        </p>
      )}
      <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {results.matches.map((match, index) => {
          const vote = votes[String(match.indexed_face_id)];
          const source = httpUrl(match.page_context_url);
          const image = httpUrl(match.source_image_url);
          const verified = match.biometrically_verified !== false;
          const engineLabel = match.source_engine ? ENGINE_LABELS[match.source_engine] ?? match.source_engine : "";
          const tierLabel = match.match_tier || (verified ? "Possible match" : "Unverified web lead");
          const subtitleParts = [tierLabel, engineLabel].filter(Boolean);

          return (
            <article key={`${match.indexed_face_id}-${index}`} className={`${card} overflow-hidden`}>
              <div className="aspect-[4/3]">
                <Photo src={image} alt={`Possible match ${index + 1}`} />
              </div>
              <div className="p-4">
                <p className="font-semibold">
                  {verified && Number.isFinite(match.confidence_percent)
                    ? `${match.confidence_percent.toFixed(1)}% similarity`
                    : "Unverified web lead"}
                </p>
                <p className="mt-0.5 text-xs text-muted">{subtitleParts.join(" | ")}</p>
                <div className="mt-1 flex flex-wrap gap-x-4 text-sm text-accent">
                  {source && (
                    <a
                      className="inline-flex min-h-11 items-center gap-1 underline"
                      href={source}
                      target="_blank"
                      rel="noreferrer noopener"
                    >
                      Source <Icon name="external" className="size-4" />
                    </a>
                  )}
                  {image && (
                    <a
                      className="inline-flex min-h-11 items-center underline"
                      href={image}
                      target="_blank"
                      rel="noreferrer noopener"
                    >
                      Original image
                    </a>
                  )}
                </div>
                <div className="border-t border-line pt-3">
                  <p className="text-sm font-medium">
                    {vote === "pending" ? "Sending feedback..." : vote ? "Feedback saved." : "Same person?"}
                  </p>
                  {!vote && (
                    <div className="mt-2 flex gap-2">
                      {[true, false].map((yes) => (
                        <button key={String(yes)} className={subtleButton} onClick={() => onVote(match, yes)}>
                          {yes ? "Yes" : "No"}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function SectionTitle({ id, number, children }: { id: string; number: string; children: ReactNode }) {
  return (
    <h2 id={id} className="flex items-center gap-3 text-[22px] leading-8 font-semibold tracking-[-.035em]">
      <span
        className="grid size-8 shrink-0 place-items-center rounded-md bg-accent-tint font-mono text-sm font-medium tracking-normal text-accent"
        aria-hidden="true"
      >
        {number}
      </span>
      {children}
    </h2>
  );
}

export default function Home() {
  const [view, setView] = useState<"search" | "index">("search");
  const [endpoint, setEndpoint] = useState(initialEndpoint);
  const [apiKey, setApiKey] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [settings, setSettings] = useState(false);
  const settingsTrigger = useRef<HTMLButtonElement | null>(null);
  const picker = useRef<HTMLInputElement>(null);
  const sampleRequest = useRef(0);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [selection, setSelection] = useState("");
  const [loadingSample, setLoadingSample] = useState("");
  const [drag, setDrag] = useState(false);
  const [web, setWeb] = useState(true);
  const [busy, setBusy] = useState(false);
  const [crawling, setCrawling] = useState(false);
  const [page, setPage] = useState("");
  const [indexed, setIndexed] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [result, setResult] = useState<SearchResult | null>(null);
  const [votes, setVotes] = useState<Record<string, string>>({});
  const connected = Boolean(apiKey || health?.has_serpapi_configured || health?.has_facecheck_configured);

  useEffect(() => {
    let active = true;
    setHealth(null);
    request<Health>(endpoint, "/health")
      .then((data) => {
        if (active) setHealth(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [endpoint, indexed, result]);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  function choose(next: File | null, name = "") {
    sampleRequest.current += 1;
    setLoadingSample("");
    if (next && !/^(image\/(jpeg|png|webp))$/i.test(next.type)) {
      setError("Choose a JPG, PNG or WebP image.");
      return;
    }
    setFile(next);
    setSelection(name);
    setResult(null);
    setVotes({});
    setError("");
    if (picker.current) picker.current.value = "";
  }

  useEffect(() => {
    if (view !== "search" || busy || settings) return;
    function paste(event: ClipboardEvent) {
      const fromFiles = Array.from(event.clipboardData?.files ?? []).find((item) => item.type.startsWith("image/"));
      if (fromFiles) {
        event.preventDefault();
        choose(fromFiles);
        return;
      }
      const items = event.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i += 1) {
        if (items[i].type.startsWith("image/")) {
          const pasted = items[i].getAsFile();
          if (pasted) {
            event.preventDefault();
            choose(pasted);
            break;
          }
        }
      }
    }
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  }, [view, busy, settings]);

  async function loadSample(sample: (typeof samples)[number]) {
    const id = ++sampleRequest.current;
    setLoadingSample(sample.name);
    setError("");
    try {
      const response = await fetch(sample.src, { signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (id === sampleRequest.current) {
        choose(new File([blob], `${sample.name.toLowerCase()}-sample.jpg`, { type: "image/jpeg" }), sample.name);
      }
    } catch {
      if (id === sampleRequest.current) {
        setLoadingSample("");
        setError("This sample couldn't load. Try another photo.");
      }
    }
  }

  function openSettings(trigger: HTMLButtonElement) {
    settingsTrigger.current = trigger;
    setSettings(true);
  }

  function closeSettings() {
    setSettings(false);
    requestAnimationFrame(() => settingsTrigger.current?.focus());
  }

  async function search(event: FormEvent) {
    event.preventDefault();
    if (!file || busy || loadingSample) return;
    setBusy(true);
    setError("");
    setResult(null);
    setVotes({});
    const body = new FormData();
    body.append("image", file);
    try {
      const data = await request<SearchResult>(endpoint, `/search?search_web=${web && connected}&top_k=24`, {
        method: "POST",
        body,
        headers: web && apiKey ? { "X-SerpApi-Key": apiKey } : undefined,
      });
      if (!Array.isArray(data.matches)) throw new Error("The service returned an unexpected search response.");
      setResult(data);
    } catch (issue) {
      setError((issue as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function crawl(event: FormEvent) {
    event.preventDefault();
    const url = httpUrl(page.trim());
    if (!url) {
      setError("Enter a public HTTP or HTTPS page URL.");
      return;
    }
    setCrawling(true);
    setError("");
    setIndexed(null);
    try {
      const data = await request<{ indexed_faces_count: number }>(endpoint, "/crawl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ page_url: url, max_images: 40 }),
      });
      if (!Number.isFinite(data.indexed_faces_count)) {
        throw new Error("The service returned an unexpected indexing response.");
      }
      setIndexed(data.indexed_faces_count);
      setPage("");
    } catch (issue) {
      setError((issue as Error).message);
    } finally {
      setCrawling(false);
    }
  }

  async function vote(match: Match, yes: boolean) {
    const key = String(match.indexed_face_id);
    if (!result || votes[key]) return;
    setError("");
    setVotes((previous) => ({ ...previous, [key]: "pending" }));
    try {
      await request(endpoint, "/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          search_id: result.search_id,
          indexed_face_id: match.indexed_face_id,
          is_match: yes,
        }),
      });
      setVotes((previous) => ({ ...previous, [key]: "saved" }));
    } catch (issue) {
      setVotes((previous) => {
        const updated = { ...previous };
        delete updated[key];
        return updated;
      });
      setError((issue as Error).message);
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      <header className="border-b border-line bg-masthead">
        <div className={`${shell} grid min-h-[72px] grid-cols-[1fr_auto] items-center gap-x-5 sm:grid-cols-[1fr_auto_1fr]`}>
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="grid size-9 shrink-0 place-items-center rounded-[9px] bg-accent text-guide-copy">
              <Icon name="scan" className="size-5" />
            </span>
            <span className="text-[23px] font-semibold tracking-[-.065em]">VeriFace</span>
          </div>
          <nav
            aria-label="Workspace"
            className="col-span-2 row-start-2 flex gap-5 sm:col-span-1 sm:row-auto sm:h-full sm:gap-6"
          >
            {(
              [
                { id: "search", icon: "search", label: "Face search" },
                { id: "index", icon: "layers", label: "Web index" },
              ] as const
            ).map(({ id, icon, label }) => (
              <button
                type="button"
                key={id}
                aria-current={view === id ? "page" : undefined}
                disabled={busy || crawling}
                onClick={() => {
                  setView(id);
                  setError("");
                }}
                className={`relative flex min-h-11 cursor-pointer items-center gap-2 whitespace-nowrap text-sm font-semibold hover:text-accent disabled:cursor-wait ${
                  view === id
                    ? "text-accent after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-accent"
                    : "text-muted"
                }`}
              >
                <Icon name={icon} className="size-4" />
                {label}
              </button>
            ))}
          </nav>
          <button
            type="button"
            className={`${subtleButton} col-start-2 row-start-1 my-3 justify-self-end sm:col-start-3`}
            onClick={(event) => openSettings(event.currentTarget)}
            disabled={busy || crawling}
          >
            <Icon name="settings" className="size-4" />
            Settings
          </button>
        </div>
      </header>

      <main className={`${shell} flex-1 pt-9 pb-9 sm:pt-[52px]`}>
        <div className="mb-7 sm:mb-9">
          <div className="flex items-center gap-2.5 font-mono text-sm font-medium text-accent">
            <span className="h-px w-6 bg-accent" aria-hidden="true" /> Image verification
          </div>
          <h1 className="mt-3 font-display text-[clamp(2.65rem,6vw,4.7rem)] leading-[1.02] tracking-[-.063em]">
            {view === "search" ? "Reverse face search" : "Web index"}
          </h1>
          <p className="mt-4 max-w-xl text-base leading-relaxed text-muted">
            {view === "search"
              ? "Start with a portrait. Look for similar faces and trace matches back to their original sources."
              : "Add photos from a public webpage to the connected search index. Each indexed face keeps a link to its source."}
          </p>
        </div>

        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.94fr)_minmax(0,1fr)]">
          {view === "search" ? (
            <form onSubmit={search} aria-labelledby="upload-heading" className={`${card} min-w-0 p-4 sm:p-6`}>
              <SectionTitle id="upload-heading" number="01">
                Add a photo
              </SectionTitle>
              <input
                ref={picker}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                hidden
                onChange={(event) => choose(event.currentTarget.files?.[0] ?? null)}
              />
              <div
                className={`mt-4 grid min-h-[210px] place-items-center rounded-[10px] border border-dashed p-4 text-center sm:p-5 ${
                  drag ? "border-accent bg-accent-tint" : "border-accent-edge bg-accent-wash"
                }`}
                onDragOver={(event) => {
                  event.preventDefault();
                  if (!busy) setDrag(true);
                }}
                onDragLeave={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDrag(false);
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  setDrag(false);
                  const dropped = event.dataTransfer.files[0];
                  if (!busy && dropped) choose(dropped);
                }}
              >
                {file ? (
                  <div className="flex w-full min-w-0 flex-wrap items-center justify-center gap-x-5 gap-y-3">
                    <div className="size-28 overflow-hidden rounded-lg border border-line">
                      <Photo src={preview} alt="Selected search photo" />
                    </div>
                    <div className="min-w-0">
                      <p className="max-w-[250px] truncate font-semibold" title={file.name}>
                        {file.name}
                      </p>
                      <div className="mt-2 flex flex-wrap justify-center gap-2">
                        <button
                          type="button"
                          className={subtleButton}
                          disabled={busy}
                          onClick={() => picker.current?.click()}
                        >
                          Replace
                        </button>
                        <button type="button" className={subtleButton} disabled={busy} onClick={() => choose(null)}>
                          Remove
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col items-center">
                    <span className="mb-2.5 grid size-11 place-items-center rounded-[10px] border border-line bg-accent-tint text-accent">
                      <Icon name="upload" className="size-5" />
                    </span>
                    <p className="text-[17px] font-semibold tracking-[-.025em]">Drop a face photo here</p>
                    <p className="mt-1 text-sm text-muted">JPG, PNG or WebP. You can also paste an image.</p>
                    <button type="button" className={`${subtleButton} mt-3`} onClick={() => picker.current?.click()}>
                      Browse files
                    </button>
                  </div>
                )}
              </div>
              <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-line pt-3">
                <label className="flex min-h-11 flex-1 cursor-pointer items-center gap-3">
                  <span className="grid size-9 shrink-0 place-items-center rounded-lg border border-line text-accent">
                    <Icon name="globe" />
                  </span>
                  <span>
                    <span className="block text-sm font-semibold">Include web results</span>
                    <span className="block text-sm text-muted">
                      {connected
                        ? "Yandex CBIR & Google Lens connected"
                        : "Requires a free SerpApi key in backend/.env or Settings"}
                    </span>
                  </span>
                  <span className="relative ml-auto grid min-h-11 min-w-11 shrink-0 place-items-center">
                    <input
                      type="checkbox"
                      role="switch"
                      aria-label="Include web results"
                      checked={web}
                      disabled={busy}
                      onChange={(event) => setWeb(event.target.checked)}
                      className="peer absolute inset-0 size-full cursor-pointer opacity-0"
                    />
                    <span className="pointer-events-none h-6 w-10 rounded-full bg-muted peer-checked:bg-accent peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-4 peer-focus-visible:outline-accent" />
                    <span className="pointer-events-none absolute top-1/2 left-[5px] size-4 -translate-y-1/2 rounded-full bg-white transition-transform peer-checked:translate-x-4" />
                  </span>
                </label>
                {!connected && (
                  <button
                    type="button"
                    className="inline-flex min-h-11 cursor-pointer items-center gap-1 rounded-sm text-sm font-semibold text-accent hover:underline"
                    onClick={(event) => openSettings(event.currentTarget)}
                  >
                    Connect key <Icon name="external" className="size-4" />
                  </button>
                )}
              </div>
              <button type="submit" disabled={!file || busy || !!loadingSample} className={`${primaryButton} mt-3`}>
                <Icon name="search" />
                {busy ? "Searching..." : "Search for matches"}
              </button>
              {loadingSample && (
                <p role="status" className="mt-3 text-sm text-muted">
                  Loading {loadingSample}&apos;s sample...
                </p>
              )}
              {busy && (
                <p role="status" className="mt-3 text-sm text-muted">
                  Running face alignment, 512D embedding, and candidate verification...
                </p>
              )}
              {error && !result && (
                <p role="alert" className="mt-3 rounded-lg bg-notice p-3 text-sm text-notice-ink">
                  {error}
                </p>
              )}
            </form>
          ) : (
            <form onSubmit={crawl} aria-labelledby="index-heading" className={`${card} min-w-0 p-4 sm:p-6`}>
              <SectionTitle id="index-heading" number="01">
                Index a webpage
              </SectionTitle>
              <label className="mt-5 block text-sm font-semibold">
                Public page URL
                <input
                  required
                  type="url"
                  className={field}
                  placeholder="https://example.com/gallery"
                  value={page}
                  onChange={(event) => setPage(event.target.value)}
                />
              </label>
              <p className="mt-3 text-sm leading-6 text-muted">
                The service checks up to 40 images on the page. Only index photos you have permission to use.
              </p>
              <button type="submit" disabled={crawling || !page.trim()} className={`${primaryButton} mt-5`}>
                <Icon name="layers" />
                {crawling ? "Indexing..." : "Index webpage"}
              </button>
              {indexed !== null && (
                <p role="status" className="mt-4 rounded-lg bg-accent-tint p-3 text-sm text-accent">
                  Added {indexed} {indexed === 1 ? "face" : "faces"} to the index.
                </p>
              )}
              {error && (
                <p role="alert" className="mt-4 rounded-lg bg-notice p-3 text-sm text-notice-ink">
                  {error}
                </p>
              )}
            </form>
          )}

          <aside className={`${card} overflow-hidden`}>
            <div className="bg-guide px-4 pt-3.5 pb-3 text-guide-copy sm:px-5">
              <div className="font-mono text-xs tracking-[.09em] uppercase">Field guide</div>
              <FaceDiagram />
              <p className="border-t border-guide-line pt-2.5 text-sm leading-5">
                {view === "search"
                  ? "Use a clear photo with one face looking toward the camera."
                  : "The index stores facial matches alongside their source URLs."}
              </p>
            </div>
            {view === "search" ? (
              <div className="px-4 py-4 sm:px-5">
                <h2 className="text-[17px] font-semibold tracking-[-.025em]">Try a sample</h2>
                <div className="mt-2.5 grid grid-cols-3 gap-2 sm:grid-cols-6 lg:grid-cols-3">
                  {samples.map((sample) => (
                    <button
                      type="button"
                      key={sample.name}
                      aria-label={`Use ${sample.name}'s sample photo`}
                      aria-pressed={selection === sample.name}
                      disabled={busy}
                      onClick={() => loadSample(sample)}
                      className={`min-w-0 cursor-pointer overflow-hidden rounded-[7px] border bg-accent-wash hover:border-accent disabled:cursor-wait ${
                        selection === sample.name ? "border-accent ring-1 ring-accent" : "border-line"
                      }`}
                    >
                      <span className="block h-11 overflow-hidden bg-accent-tint sm:h-[49px]">
                        <Photo src={sample.src} alt="" className="object-[center_42%]" />
                      </span>
                      <span className="block truncate px-1 py-0.5 text-sm font-medium text-ink">{sample.name}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="px-4 py-5 sm:px-5">
                <h2 className="font-semibold">Index status</h2>
                <p className="mt-1 text-sm text-muted">
                  {health?.indexed_faces_count !== undefined
                    ? `${health.indexed_faces_count} faces indexed`
                    : "Connect a service in Settings to see the index count."}
                </p>
              </div>
            )}
          </aside>
        </div>

        {view === "search" && result && (
          <>
            {error && (
              <p role="alert" className="mt-4 rounded-lg bg-notice p-3 text-sm text-notice-ink">
                {error}
              </p>
            )}
            <Results results={result} votes={votes} onVote={vote} />
          </>
        )}

        <p className="mt-5 flex items-start gap-2.5 text-sm leading-6 text-muted">
          <Icon name="info" className="mt-0.5 size-[18px] shrink-0" />
          Only use images you have permission to search. A possible match isn&apos;t proof of identity.
        </p>
      </main>

      {settings && (
        <Settings
          endpoint={endpoint}
          apiKey={apiKey}
          onClose={closeSettings}
          onSave={(url, key) => {
            if (url !== endpoint) {
              setResult(null);
              setIndexed(null);
            }
            setEndpoint(url);
            setApiKey(key);
            setError("");
            closeSettings();
          }}
        />
      )}
    </div>
  );
}
